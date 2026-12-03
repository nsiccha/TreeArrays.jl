@testitem "outer gathers validate layout before pooling" begin
    a = TreeData([1., 2.], :time => 1:2)
    b = TreeData([3., 4.], :dose => 1:2)
    bad = TreeData([a, b], :subject => 1:2)
    for align in (nothing, :union, :intersect)
        @test_throws "different dim structure" mean(bad; dims=:subject, align)
    end
    good = TreeData([a, TreeData([3., 4.], :time => (1, 2))], :subject => 1:2)
    @test parent(mean(good; dims=:subject)) == [2., 3.]
    @test parent(a) == [1., 2.]
    records = TreeData([
        TreeData(:field => (a=1., b=2.)),
        TreeData(:field => (a=3., c=4.)),
    ], :subject => 1:2)
    @test_throws "different dim structure" mean(records; dims=:subject)
end

@testitem "pooled kernel outputs retain independent slices" begin
    leaves = [TreeData([1. 10.; 2. 20.], :draw, :param => 1:2),
              TreeData([3. 30.; 4. 40.], :draw, :param => 1:2)]
    x = TreeData(leaves, :chain => 1:2)
    before = map(l -> copy(parent(l)), leaves)
    for f in (v -> TreeData(v, :sample), v -> TreeData(view(v, :), :sample))
        r = mapslices(f, x; dims=(:chain, :draw))
        @test parent(parent(r)[1]) == [1., 2., 3., 4.]
        @test parent(parent(r)[2]) == [10., 20., 30., 40.]
        @test !Base.mightalias(parent(parent(r)[1]), parent(parent(r)[2]))
        @test map(parent, parent(mean(r; dims=:sample))) == [2.5, 25.]
    end
    rag = TreeData([leaves[1], TreeData(reshape([3., 4.], 2, 1), :draw, :param => (2,))], :chain => 1:2)
    r = mapslices(v -> TreeData(v, :sample), rag; dims=(:draw, :chain), align=:union)
    @test parent(parent(r)[1]) == [1., 2.]
    @test parent(parent(r)[2]) == [10., 20., 3., 4.]
    @test all(parent(l) == p for (l, p) in zip(leaves, before))
end

@testitem "scratch reducers preserve wider later fields" begin
    using Statistics, NaNStatistics
    a = [1, 2, 3]
    b = [1.1, 2.2, 3.3]
    x = TreeData(:param => (; a, b), :draw)
    for reducer in (quantile, nanquantile)
        r = reducer(x, (med=0.5,); dims=:draw, threads=false)
        @test parent(parent(r).a).med == 2.
        @test parent(parent(r).b).med == 2.2
        y = TreeData(:param => (a=Float32.(a), b=b), :draw)
        @test parent(parent(reducer(y, (med=0.5,); dims=:draw)).b).med === 2.2
    end
    @test parent(parent(hdi(x; dims=:draw, mass=1)).b) == (lower=1.1, upper=3.3)
    @test a == [1, 2, 3] && b == [1.1, 2.2, 3.3]
end

@testitem "record gathers read lazy leaves once" begin
    struct LazyAuditRecords{T,F} <: AbstractVector{T}
        n::Int
        build::F
        reads::Base.RefValue{Int}
    end
    Base.size(x::LazyAuditRecords) = (x.n,)
    Base.IndexStyle(::Type{<:LazyAuditRecords}) = IndexLinear()
    Base.getindex(x::LazyAuditRecords, i::Int) = (x.reads[] += 1; x.build(i))
    for fields in (2, 8), width in (16, 64)
        names = ntuple(j -> Symbol(:p, j), fields)
        build(i) = TreeData(:field => NamedTuple{names}(ntuple(j -> fill(Float64(i+j), width), fields)), :time => 1:width)
        reads = Ref(0)
        lazy = LazyAuditRecords{typeof(build(1)),typeof(build)}(4, build, reads)
        r = mean(TreeData(lazy, :subject => 1:4); dims=:subject, threads=false)
        @test reads[] == 4
        @test parent(parent(r).p1) == fill(3.5, width)
    end
end
