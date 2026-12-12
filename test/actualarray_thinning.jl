@testitem "thin_min reads the first draw when the shortest chain has one" begin
    using OffsetArrays

    thin(x) = TreeActualArray(x; dims=:draw, align=:thin_min)
    for flipped in (false, true)
        pair(x, y) = TreeData(flipped ? [y, x] : [x, y], :chain => (:a, :b))
        many, one = [1., 2., 3.], [4.]
        expected = flipped ? [4. 1.] : [1. 4.]
        unlabelled = pair(TreeData(many, :draw), TreeData(one, :draw))
        @test collect(thin(unlabelled)) == expected

        # Coordinate and storage offsets are independent. Changing a selected
        # cell after construction must be visible through the original view.
        longer = TreeData(OffsetArray(many, -1), :draw => OffsetArray([11, 12, 13], 3))
        shorter = TreeData(one, :draw => [11])
        tree = pair(longer, shorter)
        shifted = TreeData(OffsetArray(parent(tree), -1), dims(tree)...)
        a = thin(shifted)
        @test parent(a) === shifted
        @test collect(a) == expected
        @test coords(dims(a)[1]) == [11]
        @test coords(dims(a)[2]) == (:a, :b)
        many[1] = -7
        @test a[1, flipped ? 2 : 1] == -7
        @test_throws BoundsError a[0, 1]
        @test_throws BoundsError a[1, 0]

        # The last label is present, but that position is not read.
        @test_throws "different coordinates" thin(pair(longer, TreeData(one, :draw => [13])))
        @test_throws "label" thin(pair(longer, TreeData(one, :draw)))
        @test_throws "no aligned positions" thin(pair(TreeData(Float64[], :draw), TreeData(one, :draw)))
    end
    @test_throws "no siblings" thin(TreeData(TreeData[], :chain))
    both = TreeData([TreeData([1.], :draw), TreeData([2.], :draw)], :chain)
    @test collect(thin(both)) == [1. 2.]
    longer = TreeData([TreeData([1., 2., 3.], :draw => [10, 20, 30]),
                       TreeData([4., 5.], :draw => [10, 30])], :chain)
    @test collect(thin(longer)) == [1. 4.; 3. 5.]
    @test coords(dims(thin(longer))[1]) == [10, 30]
end
