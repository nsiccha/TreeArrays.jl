@testitem "tuple axis gathers follow labels" begin
    using Statistics
    leaves = [TreeData((1., 10.), :time => (1, 2)),
              TreeData((20., 30.), :time => (2, 3))]
    x = TreeData(leaves, :subject => (1, 2))
    @test_throws "labels its `:time` axis differently" mean(x; dims=:subject)
    for (align, labels, expected) in ((:union, [1, 2, 3], [1., 15., 30.]),
                                     (:intersect, [2], [15.]))
        r = mean(x; dims=:subject, align)
        @test collect(coords(r, :time)) == labels
        @test collect(parent(r)) == expected
        vector_tree = TreeData(map(l -> TreeData(collect(parent(l)), TreeArrays.meta(l)), leaves), :subject => (1, 2))
        @test collect(parent(r)) == parent(mean(vector_tree; dims=:subject, align))
    end
    r = mapslices((v, subject) -> sum(subject), x; dims=:subject, coords=true, align=:union)
    @test parent(r) == [1, 3, 2]
    shorter = TreeData([leaves[1], TreeData((20.,), :time => (2,))], :subject)
    @test parent(mean(shorter; dims=:subject, align=:union)) == [1., 15.]
    @test parent(mean(shorter; dims=:subject, align=:intersect)) == [15.]
    @test_throws DimensionMismatch mean(shorter; dims=:subject)
    equal = TreeData([leaves[1], TreeData((3., 30.), :time => [1, 2])], :subject)
    for align in (nothing, :union, :intersect)
        @test parent(mean(equal; dims=:subject, align)) === (2., 20.)
    end
    unlabelled = TreeData([TreeData((1., 2.), :time), TreeData((3.,), :time)], :subject)
    @test_throws "unlabelled" mean(unlabelled; dims=:subject, align=:union)
    duplicate = TreeData([TreeData((1., 2.), :time => (1, 1)), leaves[1]], :subject)
    @test_throws "repeats" mean(duplicate; dims=:subject, align=:union)
    @test parent(leaves[1]) === (1., 10.) && parent(leaves[2]) === (20., 30.)
    # Axis-free positional records keep their existing tuple shape.
    records = TreeData([TreeData((1., 10.)), TreeData((3., 30.))], :subject)
    @test parent(mean(records; dims=:subject)) === (2., 20.)
    q1 = quantile(TreeData([0., 10.], :draw), TreeDim(:prob, (0.25, 0.5)); dims=:draw)
    q2 = quantile(TreeData([10., 20.], :draw), TreeDim(:prob, (0.5, 0.75)); dims=:draw)
    qs = TreeData([q1, q2], :subject)
    @test_throws "labels its `:prob` axis differently" mean(qs; dims=:subject)
    qm = mean(qs; dims=:subject, align=:union)
    @test coords(qm, :prob) == [0.25, 0.5, 0.75]
    @test parent(qm) == [2.5, 10., 17.5]
end

@testitem "scratch follows independent field types in either order" begin
    using Statistics, NaNStatistics
    a = Float32[1, 2]
    b = [16_777_217, 16_777_218]
    large = [Int64(2)^53 + 1, Int64(2)^53 + 2]
    for fields in ((; a, b), (; b, a)), threads in (false, true)
        x = TreeData(:param => fields, :draw)
        for reducer in (quantile, nanquantile)
            q = reducer(x, (med=0.5,); dims=:draw, threads)
            @test parent(parent(q).b).med == quantile(b, 0.5)
            @test parent(parent(q).a).med == quantile(a, 0.5)
        end
        intervals = hdi(x; dims=:draw, mass=1, threads)
        @test parent(parent(intervals).b) === hdi(b, 1)
        @test parent(parent(intervals).a) === hdi(a, 1)
    end
    for fields in ((a=Float64[1, 2], b=large), (b=large, a=Float64[1, 2]))
        r = hdi(TreeData(:param => fields, :draw); dims=:draw, mass=1)
        @test parent(parent(r).b) === hdi(large, 1)
    end
    @test a == Float32[1, 2] && b == [16_777_217, 16_777_218]
    # Enough independent columns to exercise task-private scratch on a four-thread run.
    draws = repeat(b, 2048, 32)
    x = TreeData(:field => (a=fill(1f0, size(draws)), b=draws), :draw, :column)
    for threads in (false, true)
        q = quantile(x, (med=0.5,); dims=:draw, threads)
        @test parent.(parent(q.b.med)) == fill(quantile(b, 0.5), 32)
        h = hdi(x; dims=:draw, mass=1, threads)
        @test parent.(parent(h.b.lower)) == fill(b[1], 32)
        @test parent.(parent(h.b.upper)) == fill(b[2], 32)
    end
end
