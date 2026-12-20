@testitem "gathered reductions infer on first compilation" begin
    # Regression: `_tmap` ran Base `map` while the gather's own `map` ran inside it, so two
    # `Base._collect` frames sat on the inference stack and inference widened the result to
    # `Vector{_A} where _A`. It did so only for whichever reduction was compiled FIRST; an already-
    # inferred inner `map` hid the bug. Give each scenario a distinct concrete leaf type
    # so its inner map cannot warm the next scenario's specialization.
    using Statistics
    struct ProbeVec{Scenario} <: AbstractVector{Float64}
        v::Vector{Float64}
    end
    Base.size(x::ProbeVec) = size(x.v)
    Base.IndexStyle(::Type{<:ProbeVec}) = IndexLinear()
    Base.getindex(x::ProbeVec, i::Int) = x.v[i]
    vals(i) = Float64.(i .+ (1:3))     # leaf i holds (i+1, i+2, i+3)
    # Literal `dims` inside a function, as at a real call site: `@inferred` on the keyword call
    # itself would pass `dims` as a runtime value, which only infers after one dispatch.
    sum_subject(x) = sum(x; dims=:subject)
    mean_subject(x) = mean(x; dims=:subject)
    mean_subject_chain(x) = mean(x; dims=(:subject, :chain))

    nested = TreeData([TreeData(ProbeVec{:nested}(vals(i)), :time => 1:3) for i in 1:4], :subject => 1:4)
    @test parent(@inferred sum_subject(nested)) == [14., 18., 22.]
    @test parent(@inferred mean_subject(nested)) == [3.5, 4.5, 5.5]

    rec = TreeData([TreeData(:field => (a=ProbeVec{:record}(vals(i)), b=ProbeVec{:record}(2 .* vals(i))), :time => 1:3)
                    for i in 1:4], :subject => 1:4)
    r = @inferred sum_subject(rec)
    @test parent(parent(r).a) == [14., 18., 22.]
    @test parent(parent(r).b) == [28., 36., 44.]

    # Two ragged levels. Pooling both outer axes infers. Reducing only the outermost one runs the
    # gather inside the gather: the same method recursing on its own result, which inference
    # still widens on a first compilation (it already did before `_serialfill!`), so
    # that case asserts values only.
    deep = TreeData([TreeData([TreeData(ProbeVec{:chain}(vals(i + c)), :time => 1:3) for c in 0:1], :chain => 1:2)
                     for i in 1:4], :subject => 1:4)
    @test parent(@inferred mean_subject_chain(deep)) == [4., 5., 6.]
    r = sum_subject(deep)
    @test map(parent, parent(r)) == [[14., 18., 22.], [18., 22., 26.]]
end

@testitem "record gathers infer each field independently" begin
    function first_sum()
        leaves = [TreeData(:stat => (a=Float32[i, i+1], b=Float64[i+2, i+3]), :t => (:a, :b))
                  for i in 1:3]
        sum(TreeData(leaves, :person); dims=:person)
    end
    r = @inferred first_sum()
    @test parent(r.a) == Float32[6, 9]
    @test parent(r.b) == [12., 15.]
    @test eltype(parent(r.a)) === Float32
    @test eltype(parent(r.b)) === Float64
end

@testitem "pooled straddle infers one result type" begin
    # Regression: the straddle test (`_isstraddle`) was a runtime Bool over dim names that are all
    # type parameters, so both of `_mapslices`'s paths stayed live and a pooled reduction inferred
    # as the Union of the straddle's result type and the outer gather's.
    using Statistics
    pooled_mean(x) = mean(x; dims=(:draw, :chain))
    pooled_std(x) = std(x; dims=(:draw, :chain))
    pooled_quantile(x) = quantile(x, (lo=0.25, hi=0.75); dims=(:draw, :chain))
    pooled_all(x) = mean(x; dims=(:draw, :chain, :param))
    chains = TreeData([TreeData(reshape(Float64.(c .+ (1:6)), 3, 2), :draw, :param => 1:2) for c in 0:1], :chain => 1:2)
    @test parent(@inferred pooled_mean(chains)) == [2.5, 5.5]
    @test parent(@inferred pooled_std(chains)) == [std([1., 2, 3, 2, 3, 4]), std([4., 5, 6, 5, 6, 7])]
    @inferred pooled_quantile(chains)
    @test parent(@inferred pooled_all(chains)) == 4.
end

@testitem "serial slice map keeps Base map's element types" begin
    # `_tmap`'s serial path replaced Base `map` (see the first test item above). It must still
    # widen a data-dependent kernel's cells exactly as `map` does, and give an empty map the
    # element type `map` infers.
    using Statistics
    x = TreeData([TreeData(Float64.(i .+ (1:3)), :time => 1:3) for i in 1:4], :subject => 1:4)
    kernel(v) = sum(v) > 15 ? 1 : 1.0
    r = mapslices(kernel, x; dims=:subject)
    expected = map(kernel, [[2., 3, 4, 5], [3., 4, 5, 6], [4., 5, 6, 7]])
    @test parent(r) == expected
    @test eltype(parent(r)) === eltype(expected) === Real
    @test map(typeof, parent(r)) == map(typeof, expected)

    empty = TreeData([TreeData(Float64[], :time => Int[]) for _ in 1:3], :subject => 1:3)
    @test parent(mean(empty; dims=:subject)) isa Vector{Float64}
    @test isempty(parent(mean(empty; dims=:subject)))
end
