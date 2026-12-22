@testitem "retained axes preserve indices and coordinate order" begin
    using OffsetArrays

    labels = [:a, :b, :c]
    m = [1.0 10 100; 3 30 300]
    for offset in (-1, 0, 4)
        ax = (1 + offset):(3 + offset)
        leaf(a) = TreeData(OffsetArray(a, 0, offset), :draw, :coef => labels)
        row(i) = TreeData(OffsetArray(m[i, :], offset), :coef => labels)
        x = leaf(m)
        for result in (mean(x; dims=:draw, threads=false),
                       mean(TreeData([row(1), row(2)], :draw); dims=:draw),
                       mean(TreeData([x, x], :chain); dims=(:draw, :chain)))
            @test axes(result, :coef) == axes(result, 1) == ax
            @test coords(result, :coef) == labels
            @test [result[i] for i in ax] == [2., 20., 200.]
        end

        # Labels agree even when sibling arrays store them at different origins.
        other = TreeData(OffsetArray(m[2, :], 2), :coef => labels)
        gathered = mean(TreeData([row(1), other], :draw); dims=:draw)
        chain = TreeData(OffsetArray(2 .* m, -1, 2), :draw, :coef => labels)
        pooled = mean(TreeData([x, chain], :chain); dims=(:draw, :chain))
        @test axes(gathered, 1) == axes(pooled, 1) == ax
        @test [gathered[i] for i in ax] == [2., 20., 200.]
        @test [pooled[i] for i in ax] == [3., 30., 300.]
    end

    empty = TreeData(OffsetArray(zeros(2, 0), 0, -1), :draw, :coef => Symbol[])
    result = mean(empty; dims=:draw)
    @test axes(result, 1) == axes(empty, 2)
    @test isempty(parent(result))
    @test eltype(result) === Float64
end

@testitem "lazy table columns keep shifted labels with their data" begin
    using Tables, OffsetArrays
    labels = OffsetArray([:a, :b, :c], 3)
    m = [1. 10. 100.; 3. 30. 300.]
    x = TreeData(OffsetArray(m, 2, -1), :draw, :coef => labels)
    reduced = mean(x; dims=:draw)
    @test Tables.columntable(reduced) == (coef=[:a, :b, :c], value=[2., 20., 200.])
    selected = selectdim(x, :coef => OffsetArray([3, 1], -1))
    @test Tables.columntable(mean(selected; dims=:draw)) == (coef=[:c, :a], value=[200., 2.])
    r = mean(TreeData(:field => (a=x, b=x)); dims=:draw)
    @test Tables.columntable(r) == (coef=[:a, :b, :c], a=[2., 20., 200.], b=[2., 20., 200.])
    ragged = TreeData(OffsetArray([reduced, selectdim(reduced, :coef => [2])], -1),
                      :subject => [:x, :y])
    rows = Tables.columntable(ragged)
    @test rows.subject == [:x, :x, :x, :y]
    @test rows.coef == [:a, :b, :c, :b]
    @test rows.value == [2., 20., 200., 20.]
end

@testitem "shifted slice map uses the same indices through widening and task chunks" begin
    using OffsetArrays

    m = repeat([1.0 2 3 4], 16384, 1)
    x = TreeData(OffsetArray(m, 0, -2), :draw, :coef)
    if Threads.nthreads() > 1
        @test TreeArrays._ntasks(size(m, 2), length(m), true) >= 2
    end
    widen(v) = first(v) == 3 ? 3.0 : Int(first(v))
    for threads in (false, true)
        r = mean(x; dims=:draw, threads)
        @test axes(r, 1) == -1:2
        @test collect(r) == [1., 2., 3., 4.]
        w = mapslices(widen, x; dims=:draw, threads)
        @test axes(w, 1) == -1:2
        @test eltype(w) === Real
        @test (w[-1], w[0], w[1], w[2]) === (1, 2, 3.0, 4)
    end
end

@testitem "numeric views and positional selection pair every label with its backing value" begin
    using OffsetArrays

    labels = [:a, :b, :c]
    m = [1.0 10 100; 3 30 300]
    for p in (m, OffsetArray(m, 0, -1), OffsetArray(m, 2, 3))
        x = TreeData(p, :draw, :coef => labels)
        @test axes(x, :coef) == axes(p, 2)
        a = TreeActualArray(x)
        @test parent(a) === x
        @test axes(a) == axes(m)
        @test coords(dims(a)[2]) === labels
        @test collect(a) == m
        @test all(i -> a[i] == m[i], eachindex(m))
        @test_throws BoundsError a[1, 0]
        @test_throws BoundsError a[1, 4]
        @test_throws BoundsError a[0, 1]
        @test_throws BoundsError a[3, 1]
        for (selector, positions) in (([1], [1]), ([3, 1, 3], [3, 1, 3]),
                                      ([true, false, true], [1, 3]), (==(:b), [2]))
            y = selectdim(x, :coef => selector)
            @test Base.mightalias(parent(y), p)
            @test coords(y, :coef) == labels[positions]
            @test collect(TreeActualArray(y)) == m[:, positions]
        end
        @test_throws BoundsError selectdim(x, :coef => [0])
        @test_throws BoundsError selectdim(x, :coef => [4])
        @test collect(TreeActualArray(selectdim(x, :draw => [2, 1]))) == m[[2, 1], :]
    end
end

@testitem "broadcasting pairs shifted trees by position" begin
    using OffsetArrays
    m = [1.0 10 100; 3 30 300]
    labels = [:a, :b, :c]
    plain = TreeData(m, :draw, :coef => labels)
    for offsets in ((0, -1), (5, -1), (0, 0))
        x = TreeData(OffsetArray(m, offsets...), :draw, :coef => labels)
        for d in (:draw, :coef)
            k = d === :draw ? 1 : 2
            centred = x .- mean(x; dims=d)
            @test axes(parent(centred)) == axes(parent(x))
            @test collect(parent(centred)) == m .- sum(m; dims=k) ./ size(m, k)
            @test dims(centred) == dims(x)
        end
        # the first tree is the reference: its indices, both trees' values by position
        for (a, b) in ((x, plain), (plain, x))
            both = a .+ 2 .* b
            @test axes(parent(both)) == axes(parent(a))
            @test collect(parent(both)) == 3 .* m
        end
    end
    leaves = [TreeData([1.0, 2], :time => [0, 1]), TreeData([3.0, 4, 5], :time => [0, 1, 2])]
    ragged, shifted = TreeData(leaves, :subject => ["x", "y"]), TreeData(OffsetArray(leaves, -1), :subject => ["x", "y"])
    for r in (ragged .+ shifted, shifted .+ ragged)
        @test map(parent, collect(parent(r))) == [[2.0, 4], [6.0, 8, 10]]
    end
end
