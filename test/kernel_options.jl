@testitem "kernel wrappers forward their documented options" begin
    @kernel (:subject => :stat) aggregate(v) = (total=sum(v),)
    @kernel (:subject => :stat) withcoords(v, c) = (total=sum(v), count=length(c))
    plain(v) = (total=sum(v),)
    @kernel (:subject => :stat) plain
    # Build and call in the same function, before any top-level reduction.
    function first_reduction()
        x = TreeData([TreeData([1., 2.], :time => (1, 2)),
                      TreeData([3., 4.], :time => (2, 3))], :subject => (:a, :b))
        x, withcoords(x; align=:union)
    end
    x, first_result = first_reduction()
    @test map(p -> parent(p).count, parent(first_result)) == [1, 2, 1]
    for f in (aggregate, withcoords, plain)
        @test_throws DimensionMismatch f(x)
        r = f(x; align=:union, threads=false)
        @test map(p -> parent(p).total, parent(r)) == [1., 5., 4.]
        @test map(p -> parent(p).total, parent(f(x; align=:union, threads=true))) == [1., 5., 4.]
    end
    @test aggregate([1., 2.]) == (total=3.,)
end

@testitem "aligned numeric views reject mixed labelling in either order" begin
    unlabelled = TreeData([1., 2.], :draw)
    labelled = TreeData([3., 4.], :draw => (10, 20))
    for leaves in ([unlabelled, labelled], [labelled, unlabelled]),
        align in (:error_equal, :truncate_min, :thin_min)
        x = TreeData(leaves, :chain)
        @test_throws "no shared labels" TreeActualArray(x; dims=:draw, align)
    end
    x = TreeData([unlabelled, TreeData([3., 4.], :draw)], :chain)
    @test Array(TreeActualArray(x; dims=:draw, align=:error_equal)) == [1. 3.; 2. 4.]
end
