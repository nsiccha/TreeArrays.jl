# Keep this extension's consumer checks separate so dependency updates can be
# verified without running the full package suite.
@testitem "NaNStatistics labelled and ragged quantiles" begin
    using NaNStatistics, Statistics, Tables

    @test Base.get_extension(TreeArrays, :TreeArraysNaNStatisticsExt) !== nothing
    bands = (lower = 0.25, median = 0.5, upper = 0.75)
    probs = values(bands)
    # Compare against NaNStatistics' public array method, one probability at a
    # time; this also checks the dependency's all-NaN convention.
    reference(v) = map(p -> NaNStatistics.nanquantile(v, p), probs)

    @testset "labelled dense slices and all three output forms" begin
        data = [1.0 NaN 10.0; NaN NaN 20.0; 3.0 NaN 30.0; 5.0 NaN 40.0]
        original = copy(data)
        labels = [:mixed, :empty, :finite]
        x = TreeData(data, :draw => 1:4, :parameter => labels)
        expected = [reference(data[:, i]) for i in axes(data, 2)]
        for threads in (false, true)
            record = nanquantile(x, bands; dims = :draw, threads)
            axis = nanquantile(x, TreeDim(:probability, probs); dims = :draw, threads)
            named = nanquantile(x, :band => bands; dims = :draw, threads)
            for result in (record, axis, named)
                @test coords(result, :parameter) == labels
            end
            for i in eachindex(labels)
                @test isequal(values(parent(parent(record)[i])), expected[i])
                @test isequal(parent(parent(axis)[i]), expected[i])
                @test coords(parent(axis)[i], :probability) == probs
                @test isequal(parent(parent(named)[i]), expected[i])
                @test coords(parent(named)[i], :band) == keys(bands)
            end
            # A scalar-probability result remains reducible across a kept axis.
            medians = nanquantile(x, TreeDim(:median, 0.5); dims = :draw, threads)
            pooled = nanquantile(medians, bands; dims = :parameter, threads)
            @test isequal(values(parent(pooled)), reference([3.0, NaN, 25.0]))
            @test isequal(data, original)
        end
    end

    @testset "ragged pooling aligns by label" begin
        a = [1.0 NaN; 3.0 30.0; NaN 50.0]
        b = [10.0 70.0; NaN 90.0]
        originals = (copy(a), copy(b))
        x = TreeData([TreeData(a, :draw, :time => [1, 3]),
                      TreeData(b, :draw, :time => [2, 3])], :subject => [:a, :b])
        pooled_dims = (:draw, :subject)
        @test_throws "align = :union" nanquantile(x, bands; dims = pooled_dims)
        expected = [reference([1.0, 3.0, NaN]), reference([10.0, NaN]),
                    reference([NaN, 30.0, 50.0, 70.0, 90.0])]
        for threads in (false, true), align in (:union, :intersect)
            labels = align == :union ? [1, 2, 3] : [3]
            record = nanquantile(x, bands; dims = pooled_dims, align, threads)
            named = nanquantile(x, :band => bands; dims = pooled_dims, align, threads)
            axis = nanquantile(x, TreeDim(:probability, probs); dims = pooled_dims, align, threads)
            for result in (record, named, axis)
                @test coords(result, :time) == labels
            end
            columns = Tables.columns(TreeTable(record))
            @test collect(columns.time) == labels
            for (i, label) in enumerate(labels)
                @test (columns.lower[i], columns.median[i], columns.upper[i]) == expected[label]
                @test parent(parent(named)[i]) == expected[label]
                @test parent(parent(axis)[i]) == expected[label]
            end
            @test isequal((a, b), originals)
        end
    end
end
