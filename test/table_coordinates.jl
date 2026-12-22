# Every row of a melt carries the coordinates of the sibling it came from, and a
# pivot never puts values recorded at different coordinates into one row.
@testitem "table coordinates come from each row's own sibling" begin
    using Statistics, Tables
    C = TreeArrays
    grid = [0.0, 1.0, 2.0]
    # `value` encodes (subject, position), so a coordinate read off the wrong sibling shows.
    subject(s, t; dims...) = TreeData(100.0s .+ (1:length(t)), :time => t; dims...)
    long(X) = Set(values.(Tables.rowtable(X)))

    @testset "a fixed dim that differs beside a shared grid" begin
        X = TreeData([subject(s, grid; dose = 20s) for s in 1:3], :subject => ["a", "b", "c"])
        @test long(X) == Set((n, grid[k], 20s, 100.0s + k) for (s, n) in enumerate(["a", "b", "c"]) for k in 1:3)
        # only the dim that differs is read per row; the shared grid still pivots
        c = Tables.columns(X)
        @test c.time isa C.AxisColumn && c.dose isa C.WalkConstColumn
        w = Tables.rowtable(TreeTable(X; wide = :time))
        @test [(r.subject, r.dose, r.time_0_0, r.time_2_0) for r in w] ==
              [("a", 20, 101.0, 103.0), ("b", 40, 201.0, 203.0), ("c", 60, 301.0, 303.0)]

        # scalar leaves, e.g. after a reduction
        draws = TreeData([TreeData(reshape(1.0s:1.0:(s + 5.0), 2, 3), :draw, :time => grid; dose = 20s) for s in 1:2], :subject => [1, 2])
        @test all(r.dose == 20 * r.subject for r in Tables.rowtable(mean(draws; dims = :draw)))
        @test all(r.dose == 20 * r.subject for r in Tables.rowtable(mean(draws; dims = (:draw, :time))))
    end

    @testset "record siblings" begin
        rec(s, t; dims...) = TreeData(:stat => (; m = subject(s, t; dims...), n = subject(-s, t; dims...)))
        X = TreeData([rec(1, [0, 1]; dose = 20), rec(2, [0, 5]; dose = 200)], :subject => ["a", "b"])
        @test long(X) == Set([("a", 0, 20, 101.0, -99.0), ("a", 1, 20, 102.0, -98.0),
                              ("b", 0, 200, 201.0, -199.0), ("b", 5, 200, 202.0, -198.0)])
        # the record's own fixed dim, and one below only one of its fields
        own = TreeData([TreeData(TreeData(:stat => (; lo = 1.0s)), TreeDim(:dose, 20s)) for s in 1:2], :subject => [1, 2])
        @test long(own) == Set([(1, 20, 1.0), (2, 40, 2.0)])
        for (rec1, cols) in ((s -> (; m = TreeData(1.0s; dose = 20s), l = 2.0s), (:subject, :m_dose, :m, :l)),
                             (s -> (; l = 2.0s, m = TreeData(1.0s; dose = 20s)), (:subject, :l, :m_dose, :m)))
            mixed = TreeData([TreeData(:stat => rec1(s)) for s in 1:2], :subject => [1, 2])
            @test Tables.schema(mixed).names == Tables.columnnames(Tables.columns(mixed)) == cols
            @test all(r.m_dose == 20 * r.subject && r.m == r.subject && r.l == 2 * r.subject for r in Tables.rowtable(mixed))
        end
    end

    @testset "deeper levels and tuple containers" begin
        study(k) = TreeData([subject(s, [0, k]; dose = 10k) for s in 1:2], :subject => ["a", "b"])
        for studies in ([study(1), study(5)], (study(1), study(5)))
            X = TreeData(studies, :study => ["x", "y"])
            @test all(r.dose == (r.study == "x" ? 10 : 50) && r.time in (r.study == "x" ? (0, 1) : (0, 5))
                      for r in Tables.rowtable(X))
        end
    end

    @testset "pivots over siblings with their own coordinates" begin
        # :band agrees everywhere, so it pivots although every subject has its own times
        ribbon(s, t) = TreeData([10.0s+1 10.0s+2; 10.0s+3 10.0s+4], :time => t, :band => (:lo, :hi))
        X = TreeData([ribbon(1, [0, 1]), ribbon(2, [0, 5])], :subject => ["a", "b"])
        @test long(TreeTable(X; wide = :band)) == Set([("a", 0, 11.0, 12.0), ("a", 1, 13.0, 14.0),
                                                       ("b", 0, 21.0, 22.0), ("b", 5, 23.0, 24.0)])
        @test_throws "not a supported Tables shape under `wide=`" Tables.columns(TreeTable(X; wide = :time))
        # widening :subject would file b's time 5 under a's time 1
        @test_throws "`:time` changes along the widened dim" Tables.columns(TreeTable(X; wide = :subject))
        doses = TreeData([subject(s, grid; dose = 20s) for s in 1:2], :subject => ["a", "b"])
        @test_throws "`:dose` changes along the widened dim" Tables.columns(TreeTable(doses; wide = :subject))
        # ... but a coordinate that varies only along ANOTHER axis is still true of the row
        both = TreeData([doses, doses], :study => ["x", "y"])
        w = Tables.rowtable(TreeTable(both; wide = :study))
        @test all(r.dose == (r.subject == "a" ? 20 : 40) && r.study_x == r.study_y for r in w) && length(w) == 6
    end

    @testset "records of differently shaped reductions share and pivot their axes" begin
        X = TreeData(reshape(1.0:30.0, 10, 3), :draw, :time => grid)
        m, q = mean(X; dims = :draw), quantile(X, (lo = 0.1, hi = 0.9); dims = :draw)
        observed = TreeData([7.0, 8.0, 9.0], :time => grid)
        for fields in ((; m, q), (; q, m), (; observed, m), (; m, observed))
            r = TreeData(:stat => fields)
            @test Tables.columns(r).time isa C.AxisColumn
            w = only(Tables.rowtable(TreeTable(r; wide = :time)))
            @test w.m_time_1_0 == Tables.columntable(m).value[2]
        end
    end

    @testset "reads stay concrete and builds stay flat" begin
        rec(i) = TreeData(:stat => (; a = 1.0i, b = i, c = Float32(i), d = Int32(i), e = UInt8(i)))
        c = Tables.columns(TreeData([rec(i) for i in 1:100], :id => 1:100))
        for k in (:a, :b, :c, :d, :e)
            @test Base.return_types(getindex, (typeof(c[k]), Int)) == [eltype(c[k])]
        end
        # one shared label object, or an equal copy per sibling: no per-sibling allocation
        cohort(n) = TreeData([subject(1, copy(grid); dose = 20) for _ in 1:n], :subject => 1:n)
        small, big = cohort(10), cohort(1000)
        Tables.columns(small); Tables.columns(big)
        @test (@allocated Tables.columns(big)) <= 2 * (@allocated Tables.columns(small))
        @test Tables.columns(big).time isa C.AxisColumn && Tables.columns(big).dose isa C.ConstColumn
    end
end
