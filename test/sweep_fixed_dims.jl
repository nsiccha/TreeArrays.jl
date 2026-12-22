@testitem "sweep fixed dimensions may occur in any position" begin
    xdim = TreeDim(:x, (1, 2))
    ydim = TreeDim(:y, (:a, :b, :c))
    fixed = TreeDim(:offset, 10)
    dimnames(X) = map(TreeArrays.name, dims(X))
    expected = [10 + x + 100 * y for x in 1:2, y in 1:3]

    for ds in ((fixed, xdim, ydim), (xdim, fixed, ydim), (xdim, ydim, fixed))
        names = map(TreeArrays.name, ds)
        cell(values) = begin
            c = NamedTuple{names}(values)
            c.offset + c.x + 100 * findfirst(==(c.y), coords(ydim))
        end
        X = map(cell, Iterators.product(ds...))
        @test parent(X) == expected
        @test size(parent(X)) == (2, 3)
        @test dimnames(X) == (:x, :y, :offset)
        @test size(X, :x) == 2
        @test size(X, :y) == 3
        @test coords(X, :x) === coords(xdim)
        @test coords(X, :y) === coords(ydim)
        @test last(dims(X)) === fixed
        @test parent(selectdim(X, :y => ==(:b))) == expected[:, 2:2]
        @test parent(sum(X; dims = :x, threads = false)) == vec(sum(expected; dims = 1))
        @test parent(stack(cell, Iterators.product(ds...))) == expected
    end

    # More than one fixed dimension retains its relative order; empty axes remain axes.
    ds = (TreeDim(:offset, 10), xdim, TreeDim(:scale, 2), TreeDim(:empty, Int[]))
    emptygrid = map(sum, Iterators.product(ds...))
    @test size(parent(emptygrid)) == (2, 0)
    @test dimnames(emptygrid) == (:x, :empty, :offset, :scale)
    @test size(emptygrid, :x) == 2 && size(emptygrid, :empty) == 0
    @test dims(emptygrid)[3:4] === (ds[1], ds[3])

    fixedgrid = map(sum, Iterators.product(TreeDim(:a, 2), TreeDim(:b, 3)))
    @test size(parent(fixedgrid)) == ()
    @test parent(fixedgrid)[] == 5
    @test dimnames(fixedgrid) == (:a, :b)

    # Any single value is one position: a string is not swept by character, and a symbol,
    # which Base cannot iterate, is no different from a number.
    for value in ("ab", :ab, 7, 1 => 2)
        sched = TreeDim(:schedule, value)
        for ds in ((xdim, sched), (sched, xdim))
            X = map(identity, Iterators.product(ds...))
            k = findfirst(==(sched), ds)
            @test size(parent(X)) == (2,)
            @test all(c -> c[k] === value, parent(X))
            @test dims(X) === (xdim, sched)
        end
        single = map(string, sched)
        @test parent(single) == string(value)
        @test dims(single) === (sched,)
        @test parent(stack(string, sched)) == string(value)
    end
    reduced = TreeDim(:gone, nothing)
    @test_throws "`gone` was reduced away" map(identity, reduced)
    @test_throws "`gone` was reduced away" map(identity, Iterators.product(xdim, reduced))

    # Axis-only products keep their argument order and arbitrary rank.
    for n in (1, 3, 6, 10)
        axes = ntuple(i -> TreeDim(Symbol(:axis, i), (1, 2)), n)
        X = map(sum, Iterators.product(axes...))
        @test dims(X) === axes
        @test parent(X) == map(sum, Iterators.product(ntuple(_ -> (1, 2), n)...))
    end
end
