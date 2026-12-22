# Pooling merges nodes together with their fixed dims. A value they share stays on the result;
# one that differs was reduced over, so the dim is reduced throughout the result.
@testitem "pooled fixed dims keep shared values and reduce differing ones" begin
    using Statistics, NaNStatistics, Tables
    struct BuiltLeaves{F,T} <: AbstractVector{T}
        n::Int
        build::F
        BuiltLeaves(n, build::F) where F = new{F,typeof(build(1))}(n, build)
    end
    Base.size(L::BuiltLeaves) = (L.n,)
    Base.getindex(L::BuiltLeaves, i::Int) = L.build(i)
    C = TreeArrays
    grid = [0.0, 1.0, 2.0]
    kinds(X) = Dict(C.name(d) => C._dimkind(d) for d in dims(X))
    fixed(X, nm) = only(C.meta(d).values for d in dims(X) if C.name(d) === nm)
    cols(X) = Tables.schema(X).names
    # 4 draws x 3 times per subject
    subject(s; dims...) = TreeData(100.0s .+ reshape(1.0:12.0, 4, 3), :draw, :time => grid; dims...)
    cohort(doses; ids = eachindex(doses)) = TreeData([subject(s; dose = d) for (s, d) in enumerate(doses)], :subject => ids)
    shared, differing = cohort([20, 20]), cohort([20, 200])

    @testset "every reducer, over subjects alone and with draws" begin
        @kernel (:draw => :spread) spread(y) = (; lo = minimum(y), hi = maximum(y))
        reducers = (mean, sum, var, std, hdi,
            (X; dims) -> quantile(X, TreeDim(:p, (0.1, 0.9)); dims),
            (X; dims) -> quantile(X, (lo = 0.1, hi = 0.9); dims),
            (X; dims) -> quantile(X, :band => (lo = 0.1, hi = 0.9); dims),
            (X; dims) -> nanquantile(X, (lo = 0.1, hi = 0.9); dims),
            (X; dims) -> mapslices(maximum, X; dims))
        for reduce in reducers, ds in (:subject, (:subject, :draw), (:draw, :subject), (:subject, :draw, :time))
            keep, drop = reduce(shared; dims = ds), reduce(differing; dims = ds)
            @test :dose in cols(keep) && all(r.dose === 20 for r in Tables.rowtable(keep))
            @test !(:dose in cols(drop))
            @test filter(!=(:dose), cols(keep)) == cols(drop)
            # the numbers do not depend on the metadata
            strip(X) = map(r -> Base.structdiff(r, NamedTuple{(:dose,)}), Tables.rowtable(X))
            @test isequal(strip(keep), strip(drop))
        end
        # `@kernel` pools through the same entry
        @test !(:dose in cols(spread(mean(differing; dims = :subject))))
    end

    @testset "what the result carries" begin
        m = mean(shared; dims = :subject)
        @test kinds(m)[:dose] === :fixed && fixed(m, :dose) === 20
        m = mean(differing; dims = :subject)
        @test kinds(m)[:dose] === :ghost && kinds(m)[:subject] === :ghost
        # only the dim that differs, and the input keeps its own values
        two = TreeData([subject(s; dose = 20s, arm = :a) for s in 1:2], :subject)
        m = mean(two; dims = (:subject, :draw))
        @test kinds(m)[:dose] === :ghost && fixed(m, :arm) === :a
        @test [fixed(x, :dose) for x in parent(two)] == [20, 40]
        # the reduced dim can be named again, like any other
        @test kinds(mean(m; dims = (:dose, :time)))[:dose] === :ghost
        # equal labels in different types agree, as they do in a table; the first one is kept
        @test fixed(mean(TreeData([subject(1; dose = 20), subject(2; dose = 20.0)], :subject); dims = :subject), :dose) === 20
        @test fixed(mean(TreeData([subject(s; dose = NaN) for s in 1:2], :subject); dims = :subject), :dose) === NaN
        # reducing within each subject pools nothing
        @test [r.dose for r in Tables.rowtable(mean(differing; dims = (:draw, :time)))] == [20, 200]
        # a subject compared with the pooled mean keeps its own dose
        centred = subject(1; dose = 20) .- mean(differing; dims = :subject)
        @test fixed(centred, :dose) === 20 && all(==(-50), parent(centred))
    end

    @testset "siblings of the result share one layout" begin
        # subjects agree within study "x" but not within "y"
        grid2(d) = TreeData([subject(s; dose = d[k, s]) for k in 1:2, s in 1:2], :study => ["x", "y"], :subject => [1, 2])
        nested(d) = TreeData([TreeData([subject(s; dose = d[k, s]) for s in 1:2], :subject => [1, 2]) for k in 1:2], :study => ["x", "y"])
        for build in (grid2, nested)
            m = mean(build([20 20; 20 200]); dims = :subject)
            @test isconcretetype(eltype(parent(m)))
            @test cols(m) == (:study, :draw, :time, :value)
            # each study has a dose of its own: every pooled value is still one subject group's
            m = mean(build([20 20; 200 200]); dims = :subject)
            @test all(r.dose == (r.study == "x" ? 20 : 200) for r in Tables.rowtable(m))
            @test !(:dose in cols(mean(m; dims = :study)))
        end
        # pooling the outer level compares each subject with itself across studies
        across = mean(nested([20 200; 20 200]); dims = :study)
        @test all(r.dose == (r.subject == 1 ? 20 : 200) for r in Tables.rowtable(across))
        @test !(:dose in cols(mean(nested([20 200; 20 100]); dims = :study)))
    end

    @testset "records" begin
        rec(s, d) = TreeData(:stat => (; a = subject(s; dose = d), b = subject(-s; dose = d)))
        own(s, d) = TreeData(TreeData(:stat => (; a = [1.0s, 2s], b = [3.0s, 4s]), :time => [0, 1]), TreeDim(:dose, d))
        for build in (rec, own)
            keep, drop = (mean(TreeData([build(s, d[s]) for s in 1:2], :subject); dims = :subject) for d in ((20, 20), (20, 200)))
            @test all(r.dose == 20 for r in Tables.rowtable(keep))
            @test !(:dose in cols(drop)) && filter(!=(:dose), cols(keep)) == cols(drop)
        end
        # a record whose fields are cohorts
        m = mean(TreeData(:stat => (; a = differing, b = differing)); dims = :subject)
        @test cols(m) == (:draw, :time, :a, :b)
    end

    @testset "aligned leaves" begin
        uneven(d; n = 3) = TreeData([TreeData(10.0s .+ (1:k), :time => 1:k; dose = d[s]) for (s, k) in enumerate((2, n))], :subject)
        draws(d) = TreeData([TreeData(rand(5, k), :draw, :time => 1:k; dose = d[s]) for (s, k) in enumerate((2, 3))], :subject)
        for align in (:union, :intersect)
            @test all(r.dose == 20 for r in Tables.rowtable(mean(uneven((20, 20)); dims = :subject, align)))
            @test cols(mean(uneven((20, 200)); dims = :subject, align)) == (:time, :value)
            @test all(r.dose == 20 for r in Tables.rowtable(mean(draws((20, 20)); dims = (:subject, :draw), align)))
            @test cols(mean(draws((20, 200)); dims = (:subject, :draw), align)) == (:time, :value)
        end
        # subjects are matched by label: "b" has one dose, although it sits at another position
        study(ids, doses) = TreeData([subject(s; dose) for (s, dose) in enumerate(doses)], :subject => ids)
        X = TreeData([study(["a", "b"], [20, 200]), study(["b", "c"], [200, 50])], :study)
        m = mean(X; dims = :study, align = :union)
        @test all(r.dose == (a = 20, b = 200, c = 50)[Symbol(r.subject)] for r in Tables.rowtable(m))
        X = TreeData([study(["a", "b"], [20, 200]), study(["b", "c"], [20, 50])], :study)
        @test !(:dose in cols(mean(X; dims = :study, align = :union)))
    end

    @testset "other containers" begin
        positional(d) = TreeData((subject(1; dose = d[1]), subject(2; dose = d[2])), :subject => (1, 2))
        @test all(r.dose == 20 for r in Tables.rowtable(mean(positional((20, 20)); dims = :subject)))
        @test !(:dose in cols(mean(positional((20, 200)); dims = :subject)))
        # an untyped container, filled in a loop, and siblings whose storage types differ
        untyped(d) = TreeData(TreeData[subject(1; dose = d[1]),
            TreeData(view(parent(subject(2)), :, :), :draw, :time => view(grid, :); dose = d[2])], :subject)
        @test all(r.dose == 20 for r in Tables.rowtable(mean(untyped((20, 20)); dims = :subject)))
        @test !(:dose in cols(mean(untyped((20, 200)); dims = :subject)))
        jagged(d) = TreeData(TreeData[untyped(d), differing], :study)
        @test cols(mean(jagged((20, 20)); dims = :subject)) == (:study, :draw, :time, :value)
        # an empty kept branch keeps its siblings' schema
        empty = TreeData([shared, TreeData(typeof(subject(1; dose = 20))[], :subject => 1:0)], :study)
        m = mean(empty; dims = :draw)
        @test eltype(parent(parent(m)[2])) === eltype(parent(parent(m)[1]))
    end

    @testset "each lazily built leaf is still built once" begin
        builds = Ref(0)
        X = TreeData(BuiltLeaves(4, i -> (builds[] += 1; TreeData(fill(1.0i, 25), :row; dose = 20i))), :boot)
        builds[] = 0
        @test kinds(mean(X; dims = :boot))[:dose] === :ghost
        @test builds[] == 4
    end

    @testset "inference" begin
        over_subject(X) = mean(X; dims = :subject)
        over_both(X) = mean(X; dims = (:subject, :draw))
        over_draw(X) = mean(X; dims = :draw)
        plain = TreeData([subject(s) for s in 1:2], :subject)
        for f in (over_subject, over_both)
            @test isconcretetype(only(Base.return_types(f, (typeof(plain),))))
            # shared or reduced: two types, which a function barrier or union splitting handles
            both = only(Base.return_types(f, (typeof(shared),)))
            @test Set(Base.uniontypes(both)) == Set((typeof(f(shared)), typeof(f(differing))))
        end
        @test isconcretetype(only(Base.return_types(over_draw, (typeof(shared),))))
    end
end

# A reduction to one number per leaf leaves the dims on the leaf. Reducing over the leaves next must
# merge those dims like any other leaf's, so that reducing in steps describes the same result.
@testitem "reducing scalar leaves keeps the dims they carry" begin
    using Statistics, Tables
    C = TreeArrays
    described(X) = map(d -> C.name(d) => C.meta(d).values, dims(X))
    subject(s; dims...) = TreeData(100.0s .+ reshape(1.0:6.0, 2, 3), :draw, :time => [0.0, 1.0, 2.0]; dims...)
    cohort(doses) = TreeData([subject(s; dose = d) for (s, d) in enumerate(doses)], :subject)
    plain = TreeData([subject(s) for s in 1:2], :subject)
    shared, differing = cohort((20, 20)), cohort((20, 200))
    inner(X) = mean(X; dims = (:draw, :time))
    rows(X) = Tables.rowtable(X)

    @testset "in steps == in one call" begin
        for X in (plain, shared, differing)
            one, two = mean(X; dims = (:draw, :time, :subject)), mean(inner(X); dims = :subject)
            @test isequal(described(one), described(two)) && parent(one) ≈ parent(two)
            # reduced dims are listed in the order they were reduced
            three = mean(mean(mean(X; dims = :draw); dims = :time); dims = :subject)
            @test isequal(Set(described(three)), Set(described(one))) && parent(three) ≈ parent(one)
        end
        # kernels that return an axis or a record
        for p in (:band => (lo = 0.1, hi = 0.9), (lo = 0.1, hi = 0.9)), X in (plain, shared, differing)
            one = quantile(X, p; dims = (:draw, :time, :subject))
            @test isequal(described(one), described(quantile(inner(X), p; dims = :subject)))
        end
        # studies with their own dose keep it. One that mixes doses reduces it in both.
        studies(ds...) = TreeData([cohort(d) for d in ds], :study)
        for X in (studies((20, 20), (200, 200)), studies((20, 20), (20, 200)))
            one, two = mean(X; dims = (:draw, :time, :subject)), mean(inner(X); dims = :subject)
            @test all(isequal(described(a), described(b)) for (a, b) in zip(parent(one), parent(two)))
            @test isequal(rows(one), rows(two))
        end
        @test [r.dose for r in rows(mean(inner(studies((20, 20), (200, 200))); dims = :subject))] == [20, 200]
    end

    @testset "each kept position keeps its own value" begin
        # replicates of a cohort: averaging over them is per subject
        reps(X) = TreeData([inner(X) for _ in 1:3], :rep)
        @test [(r.subject, r.dose) for r in rows(mean(reps(differing); dims = :rep))] == [(1, 20), (2, 200)]
        grid(dose) = TreeData([inner(subject(10a + b; dose = dose(a, b))) for a in 1:2, b in 1:3], :study, :subject)
        @test [(r.study, r.dose) for r in rows(mean(grid((a, b) -> 20a); dims = :subject))] == [(1, 20), (2, 40)]
        @test !(:dose in Tables.schema(mean(grid((a, b) -> 20b); dims = :subject)).names)
        # subjects matched by label
        study(ids, doses) = TreeData([inner(subject(s; dose = d)) for (s, d) in enumerate(doses)], :subject => ids)
        X = TreeData([study(["a", "b"], [20, 200]), study(["b", "c"], [200, 50])], :study)
        for (align, want) in (:union => ["a" => 20, "b" => 200, "c" => 50], :intersect => ["b" => 200])
            @test sort([r.subject => r.dose for r in rows(mean(X; dims = :study, align))]) == want
        end
        positional = TreeData((inner(subject(1; dose = 20)), inner(subject(2; dose = 20))), :subject => (1, 2))
        @test only(rows(mean(positional; dims = :subject))).dose == 20
    end

    @testset "numbers without a fixed dim stay a numeric array" begin
        grid = TreeData([inner(subject(10a + b)) for a in 1:2, b in 1:3], :study, :subject)
        m = mean(grid; dims = :subject)
        @test parent(m) isa Vector{Float64}
        @test isequal(described(m), (:study => missing, :draw => nothing, :time => nothing, :subject => nothing))
        m = mean(TreeData([inner(plain) for _ in 1:3], :rep); dims = :rep)
        @test parent(m) isa Vector{Float64} && parent(m) ≈ map(parent, parent(inner(plain)))
        @test map(C.name, dims(m)) == (:subject, :draw, :time, :rep)
        # leaves without dims are plain numbers, before and after
        m = mean(TreeData([TreeData(1.0), TreeData(3.0)], :subject); dims = :subject)
        @test parent(m) === 2.0 && map(C.name, dims(m)) == (:subject,)
    end

    @testset "records" begin
        rec(s, d) = TreeData(:stat => (; a = subject(s; dose = d), b = subject(-s; dose = d)))
        records(doses) = TreeData([rec(s, d) for (s, d) in enumerate(doses)], :subject)
        for (doses, X) in ((20, 20) => shared, (20, 200) => differing)
            m = mean(inner(records(doses)); dims = :subject)
            # `:subject` is on the record, which also repeats its fields' dims
            one = Set(described(mean(X; dims = (:draw, :time, :subject))))
            @test isequal(Set(filter(p -> first(p) !== :stat, collect(described(m)))), one)
            @test issubset(described(m.a), one)
            row = only(rows(m))
            @test row.a == 153.5 && row.b == -146.5
            @test propertynames(row) == (X === shared ? (:dose, :a, :b) : (:a, :b))
        end
        # a fixed dim that the record repeats from its fields is one column
        @test rows(inner(rec(1, 20))) == [(dose = 20, a = 103.5, b = -96.5)]
        @test rows(inner(records((20, 200)))) == [(subject = 1, dose = 20, a = 103.5, b = -96.5),
                                                  (subject = 2, dose = 200, a = 203.5, b = -196.5)]
        over_time = mean(mean(records((20, 20)); dims = :draw); dims = :subject)
        @test map(r -> (r.time, r.dose), rows(over_time)) == [(0.0, 20), (1.0, 20), (2.0, 20)]
        for X in (inner(rec(1, 20)), inner(records((20, 200))), over_time)
            @test Tables.schema(X).names == propertynames(Tables.columns(X))
        end
        # one that only the record has keeps its column, and one that contradicts the fields is refused
        scalars(; k...) = TreeData(:stat => (; a = TreeData(1.0; k...), b = TreeData(2.0; k...)))
        own(d; k...) = TreeData(parent(scalars(; k...)), merge(C.meta(scalars(; k...)), (; dims = (C.TreeDim(:dose, d), dims(scalars(; k...))...))))
        @test rows(own(20)) == [(dose = 20, a = 1.0, b = 2.0)] == rows(own(20; dose = 20))
        @test_throws "container dim `:dose` is 30, but the record's fields carry 20" Tables.columns(own(30; dose = 20))
    end

    @testset "inference" begin
        over_subject(X) = mean(X; dims = :subject)
        x = inner(plain)
        @test isconcretetype(only(Base.return_types(over_subject, (typeof(x),))))
        x, y = inner(shared), inner(differing)
        both = only(Base.return_types(over_subject, (typeof(x),)))
        @test Set(Base.uniontypes(both)) == Set((typeof(over_subject(x)), typeof(over_subject(y))))
    end
end
