@testitem "record reductions cannot skip the field axis" begin
    # A field-wise reduction preserves the record axis, so it cannot satisfy
    # a request to reduce that axis too (decision 1cw29xd).
    r = TreeData(:stat => (a = TreeData([1.0, 2, 3], :draw),
                           b = TreeData([10.0, 20, 30], :draw)))
    for dims in (:stat, (:stat, :draw), (:draw, :stat))
        @test_throws "record field axis :stat" mean(r; dims)
    end
    m = mean(r; dims=:draw)
    @test parent(m.a) == 2.0
    @test parent(m.b) == 20.0

    # Inner records use the same check, even when the public entry is ragged.
    nested = TreeData([r], :subject)
    @test_throws "record field axis :stat" mapslices(sum, nested; dims=[:draw, :stat])
    @test_throws "exists nowhere in this tree" mean(r; dims=(:draw, :stta))
    @test_throws "exists nowhere in this tree" mean(r; dims=(:stat, :stta))
    mixed = TreeData(:stat => (a = r.a, b = TreeData([4.0, 5], :other)))
    @test_throws "heterogeneous-dims shape" mean(mixed; dims=:draw)

    # A record can still pool unequal draw counts across chains within a field.
    chains = TreeData([r.a, TreeData([10.0], :draw)], :chain)
    pooled = mean(TreeData(:stat => (a = chains,)); dims=(:draw, :chain))
    @test parent(pooled.a) == 4.0
end

# A posterior summary table -- one wide row per kept coordinate, a column per
# statistic -- from one draw tree (snag treearrays-one-w-9e960978). Two routes:
# one `@kernel` record (one call, one tree walk), or a record whose fields are
# separate reductions, possibly of different trees sharing the kept axes.
@testitem "summary records melt wide; record fields must share coordinates" begin
    using Statistics, Tables
    A = reshape(Float64.(1:600), 100, 3, 2) .+ reshape([0.5, -40.0, 9.0], 1, 3, 1)
    coefs, outs = [:a, :b, :c], [:wk, :cit]
    X = TreeData(A, :draw, :coefficient => coefs, :outcome => outs)
    Q = (q05 = 0.05, q50 = 0.5, q95 = 0.95)
    sep = (q = Tables.columntable(quantile(X, Q; dims = :draw)),
           mean = Tables.columntable(mean(X; dims = :draw)),
           sd = Tables.columntable(std(X; dims = :draw)),
           p = Tables.columntable(mapslices(v -> mean(>(0), v), X; dims = :draw)))

    # The one-call recipe: a `@kernel` returning one flat record per slice.
    @kernel (:draw => :stat) function draw_summary(v)
        (; mean = mean(v), sd = std(v), NamedTuple{keys(Q)}(quantile(v, values(Q)))..., p_positive = mean(>(0), v))
    end
    k = Tables.columntable(draw_summary(X))
    @test keys(k) == (:coefficient, :outcome, :mean, :sd, :q05, :q50, :q95, :p_positive)
    @test k.coefficient == sep.q.coefficient && k.outcome == sep.q.outcome
    @test k.mean == sep.mean.value && k.sd == sep.sd.value && k.p_positive == sep.p.value
    @test all(k[n] == sep.q[n] for n in keys(Q))

    # A record of reductions melts the same way, and a record-valued field (named
    # quantiles, `hdi`) flattens with its field-name prefix in EITHER position. With
    # `mean` first the schema used to advertise one `q` column whose read threw.
    for r in (TreeData(:stat => (mean = mean(X; dims = :draw), q = quantile(X, Q; dims = :draw))),
              TreeData(:stat => (q = quantile(X, Q; dims = :draw), mean = mean(X; dims = :draw))))
        c = Tables.columntable(r)
        @test Set(keys(c)) == Set((:coefficient, :outcome, :mean, :q_q05, :q_q50, :q_q95))
        @test Tables.schema(r).names == keys(c)
        @test c.coefficient == sep.q.coefficient && c.outcome == sep.q.outcome
        @test c.mean == sep.mean.value
        @test c.q_q05 == sep.q.q05 && c.q_q50 == sep.q.q50 && c.q_q95 == sep.q.q95
    end
    h = Tables.columntable(TreeData(:stat => (mean = mean(X; dims = :draw), hdi = hdi(X; dims = :draw))))
    @test keys(h) == (:coefficient, :outcome, :mean, :hdi_lower, :hdi_upper)
    @test h.hdi_lower == Tables.columntable(hdi(X; dims = :draw)).lower

    # A field from ANOTHER tree joins when it carries the same labels; ghosts (the
    # reduced `:draw`) may differ, so a raw tree sits beside a reduction.
    observed = TreeData(reshape(Float64.(1:6), 3, 2), :coefficient => coefs, :outcome => outs)
    o = Tables.columntable(TreeData(:stat => (observed = observed, mean = mean(X; dims = :draw))))
    @test keys(o) == (:coefficient, :outcome, :observed, :mean)
    @test o.observed == 1.0:6.0 && o.mean == sep.mean.value

    # Coordinates are read from the FIRST field, so a field with other labels -- or the
    # same labels in another order -- refuses by name instead of melting its values
    # under the first field's labels.
    reordered = TreeData(A[:, [3, 2, 1], :], :draw, :coefficient => reverse(coefs), :outcome => outs)
    relabelled = TreeData(A, :draw, :coefficient => [:x, :y, :z], :outcome => outs)
    for other in (reordered, relabelled)
        r = TreeData(:stat => (mean = mean(X; dims = :draw), other = mean(other; dims = :draw)))
        @test_throws "record field `:other` disagrees with field `:mean` on dim `:coefficient`" Tables.columns(r)
    end
    relabelled_raw = TreeData(reshape(Float64.(1:6), 3, 2), :coefficient => [:x, :y, :z], :outcome => outs)
    @test_throws "disagrees" Tables.columns(TreeData(:stat => (observed = relabelled_raw, mean = mean(X; dims = :draw))))
    # ... also below an outer axis (a ragged field whose second subject differs) ...
    rag(t2) = TreeData([TreeData(reshape(Float64.(1:(10 * length(t))), 10, :), :draw, :time => t)
                        for t in ([0.5, 1.0, 2.0], t2)], :subject => [:s1, :s2])
    ok = Tables.columntable(TreeData(:stat => (a = mean(rag([0.5, 1.5, 4.0, 8.0]); dims = :draw),
                                               b = quantile(rag([0.5, 1.5, 4.0, 8.0]), Q; dims = :draw))))
    @test keys(ok) == (:subject, :time, :a, :b_q05, :b_q50, :b_q95) && length(ok.a) == 7
    @test_throws "record field `:b` disagrees" Tables.columns(TreeData(:stat => (
        a = mean(rag([0.5, 1.5, 4.0, 8.0]); dims = :draw), b = mean(rag([0.5, 1.5, 4.0, 9.0]); dims = :draw))))
    # ... and for a record reduced from a record tree whose fields are labelled apart.
    post = TreeData(:param => (; beta = TreeData(randn(50, 2), :draw, :coef => [:x1, :x2]),
                                 gamma = TreeData(randn(50, 2), :draw, :coef => [:z1, :z2])))
    @test_throws "record field `:gamma` disagrees with field `:beta` on dim `:coef`" Tables.columns(mean(post; dims = :draw))
    same = TreeData(:param => (; beta = TreeData(randn(50, 2), :draw, :coef => [:x1, :x2]),
                                 gamma = TreeData(randn(50, 2), :draw, :coef => [:x1, :x2])))
    @test keys(Tables.columntable(mean(same; dims = :draw))) == (:coef, :beta, :gamma)
end
