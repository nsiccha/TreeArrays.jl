@testitem "every field carries every requested dimension" begin
    using Tables

    left = TreeData([1.0 10 100; 3 30 300], :draw, :chain)
    right = TreeData([7.0, 13.0], :draw)
    record = TreeData(:field => (; left, right))
    for dims in ((:draw, :chain), (:chain, :draw))
        @test_throws "record field `:right`. Missing (:chain,)" mean(record; dims)
        @test_throws "Missing (:chain,)" sum(TreeData([record], :group); dims)
        @test_throws "Missing (:chain,)" mapslices(sum, TreeData(TreeData[left, right], :group); dims)
        @test_throws "Missing (:chain,)" mean(TreeData(:outer => (inner=record,)); dims)
        @test_throws "Missing (:chain,)" mean(TreeData(:field => (a=left, b=mean(right; dims=:draw))); dims)
        @test_throws "heterogeneous-dims shape" mean(TreeData(:field => (a=left, b=1.)); dims)
    end
    @test_throws "exists nowhere" mean(record; dims=(:draw, :chian))
    @test_throws "record field axis" mean(record; dims=(:draw, :field))
    m = mean(record; dims=:draw)
    @test parent(m.left) == [2., 20., 200.]
    @test parent(m.right) == 10.
    @test parent(mean(m; dims=:draw).right) == 10.

    # A reduced axis still counts. Only the live axis is passed to the kernel.
    prior = mean(left; dims=:chain)
    complete = TreeData(:field => (a=left, b=prior))
    r = mean(complete; dims=(:draw, :chain))
    @test parent(r.a) == parent(r.b) == 74.
    @test Tables.columntable(r) == (a=[74.], b=[74.])
    @test size(r, :field) == 2
    @test_throws "reduced dim" size(r, :chain)
    @test mean(r; dims=(:chain, :draw)) == r

    # Reduction metadata can live on an outer container above the field.
    chains = TreeData([right, TreeData([4.], :draw)], :chain)
    pooled = mean(TreeData(:field => (x=chains,)); dims=(:draw, :chain))
    @test parent(pooled.x) == 8.
    stats = quantile(left, (mid=0.5,); dims=:draw)
    @test parent(mean(stats; dims=(:draw, :chain)).mid) == 74.
end

@testitem "empty ragged branches retain the reduced child schema" begin
    using NaNStatistics, Tables

    leaf = TreeData(ones(4, 3), :draw, :time => 1:3)
    cell(n) = TreeData(fill(leaf, n), :assay => 1:n)
    tree = TreeData([cell(1), cell(0)], :subject)
    result = nanquantile(tree, :band => (lo=0.1, mid=0.5, hi=0.9); dims=:draw)
    full, empty = parent(result)
    @test eltype(parent(empty)) === eltype(parent(full))
    @test Tables.schema(empty).names == (:assay, :time, :band, :value)
    @test length(Tables.rowtable(result)) == 9
end

@testitem "reducing a fully reduced tree again is a no-op for either storage" begin
    using Statistics
    draws = [1.0, 2, 6]
    # a scalar backing after the first reduction, and its 0-dimensional array twin
    scalar = mean(TreeData(draws, :draw); dims=:draw)
    dense = TreeData(fill(3.0), TreeDim(:draw, nothing))
    for x in (scalar, dense), f in (mean, sum, x -> mapslices(maximum, x; dims=:draw))
        again = f === mean || f === sum ? f(x; dims=:draw) : f(x)
        @test only(parent(again)) == 3.0
        @test map(TreeArrays.name, dims(again)) == (:draw,)
    end
    @test_throws "exists nowhere in this tree" mean(scalar; dims=:drw)
end
