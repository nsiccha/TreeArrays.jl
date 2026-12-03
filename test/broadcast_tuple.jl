@testitem "broadcasting positional leaves" begin
    using Statistics

    @testset "tuple lengths and scalar types" begin
        for values in ((), (2,), (1, 2, 3), (1.0, 2.0f0, 3 // 2, 4, 5, 6, 7))
            labels = ntuple(identity, length(values))
            X = TreeData(values, :position => labels; group = :a)
            Y = sqrt.(X .* X .+ 1)
            @test Y isa TreeTuple
            @test parent(Y) == sqrt.(values .* values .+ 1)
            @test dims(Y) == dims(X)
            @test coords(Y, :position) === labels
            @test parent(X) === values
            @test parent(X .+ X) == values .+ values
            @test parent(X .+ Ref(2)) == values .+ 2
        end
    end

    @testset "public constructors compose" begin
        X = TreeData(collect(1.0:10.0), :draw)
        levels = (0.1, 0.5, 0.9)
        Q = quantile(X, TreeDim(:band, levels); dims = :draw, threads = false)
        Y = exp.(Q)
        @test parent(Y) == exp.(quantile(parent(X), levels))
        @test dims(Y) == dims(Q)
        @test coords(Y, :band) === levels
        @test parent(X) == collect(1.0:10.0)

        S = map(abs2, TreeDim(:dose, (1, 2, 3)))
        @test parent(S .- 1) == (0, 3, 8)
        @test dims(S .- 1) == dims(S)

        nested = TreeData((S, S), :subject => (:a, :b))
        R = nested .+ nested
        @test map(parent, parent(R)) == ((2, 8, 18), (2, 8, 18))
        @test dims(R) == dims(nested)
        @test all(child -> dims(child) == dims(S), parent(R))

        record = TreeData(:field => (a = S, b = Q))
        transformed = record .* 2
        @test parent(transformed.a) == 2 .* parent(S)
        @test parent(transformed.b) == 2 .* parent(Q)
        @test dims(transformed) == dims(record)

        lookup = [10, 20, 30]
        indices = TreeData((1, 3), :position => (:first, :last))
        @test parent(getindex.(Ref(lookup), indices)) == (10, 30)
        @test lookup == [10, 20, 30]
    end

    @testset "axis checks still precede scalar computation" begin
        X = TreeData((1, 2), :position => (:a, :b))
        @test_throws "outer axes" X .+ TreeData((3, 4), :position => (:b, :a))
        @test_throws "outer axes" X .+ TreeData((3, 4), :other => (:a, :b))
        @test_throws "outer axes" X .+ TreeData((3,), :position => (:a,))
        @test_throws "plain Array" X .+ [3, 4]
    end
end
