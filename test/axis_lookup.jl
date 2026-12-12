@testitem "named-axis lookup traverses children once" begin
    # A lazy container makes structural work observable without timing or an
    # allocation threshold. Looking up an inner axis must read each child once.
    struct CountedChildren{T} <: AbstractVector{T}
        children::Vector{T}
        reads::Base.RefValue{Int}
    end
    Base.size(x::CountedChildren) = size(x.children)
    Base.IndexStyle(::Type{<:CountedChildren}) = IndexLinear()
    Base.getindex(x::CountedChildren, i::Int) = (x.reads[] += 1; x.children[i])

    leaf(n) = TreeData(zeros(n), :time => 1:n)
    for depth in (1, 4, 12)
        reads = Ref(0)
        tree = leaf(3)
        for _ in 1:depth
            tree = TreeData(CountedChildren(TreeData[tree], reads), :group => 1:1)
        end
        @test size(tree, :time) == 3
        @test reads[] == depth
        reads[] = 0
        @test axes(tree, :time) == Base.OneTo(3)
        @test reads[] == depth
    end

    reads = Ref(0)
    tree = TreeData(CountedChildren([leaf(3) for _ in 1:20], reads), :group => 1:20)
    @test size(tree, :time) == 3
    @test reads[] == 20
end

@testitem "named axes compare origins while size compares lengths" begin
    using OffsetArrays
    a = TreeData(OffsetArray([1., 2.], -1), :time)
    b = TreeData([3., 4.], :time)
    for tree in (TreeData([a, b], :group), TreeData(:field => (; a, b)))
        @test size(tree, :time) == 2
        @test_throws "different indices" axes(tree, :time)
    end
    @test axes(TreeData([a, a], :group), :time) == 0:1
    @test axes(TreeData(:field => (a=a, b=a)), :time) == 0:1
end

@testitem "named-axis lookup preserves agreement and errors" begin
    leaf(n) = TreeData(zeros(n), :time => 1:n)
    record = TreeData(:field => (a = leaf(3), b = leaf(3)))
    rawrecord = TreeData(:field => (a = zeros(3), b = zeros(3)), :time)
    for tree in (record, rawrecord, TreeData((leaf(3), leaf(3)), :group => (:a, :b)),
                 TreeData(reshape([leaf(3) for _ in 1:4], 2, 2), :group, :site))
        @test size(tree, :time) == 3
        @test axes(tree, :time) == Base.OneTo(3)
        @test_throws "no dim `:absent`" size(tree, :absent)
    end
    @test size(record, :field) == 2
    @test size(TreeData(zeros(0), :time), :time) == 0
    @test size(TreeData([leaf(0), leaf(0)], :group), :time) == 0
    @test_throws "no dim `:time`" size(TreeData(TreeData[], :group), :time)
    @test_throws "no dim `:time`" size(TreeData((), :group), :time)

    unequal = TreeData([leaf(3), leaf(5), leaf(4)], :group)
    @test_throws "child 2: 5" size(unequal, :time)
    @test_throws "child 2: 5" axes(unequal, :time)
    unequal_record = TreeData(:field => (a = zeros(3), b = zeros(5)), :time)
    @test_throws "field 2: 5" size(unequal_record, :time)
    absent = TreeData(zeros(3), :other)
    for leaves in ([leaf(3), absent], [absent, leaf(3)], [leaf(3), leaf(5), absent])
        @test_throws "some children" size(TreeData(leaves, :group), :time)
    end
    fixed = TreeData(1.0; time = 2.0)
    reduced = TreeData(1.0, TreeDim(:time, nothing))
    @test_throws "fixed dim" size(fixed, :time)
    @test_throws "reduced dim" size(reduced, :time)
    # A later invalid leaf must not be hidden by earlier disagreement.
    @test_throws "fixed dim" size(TreeData(TreeData[leaf(3), leaf(5), fixed], :group), :time)
    @test_throws "reduced dim" size(TreeData(TreeData[absent, leaf(3), reduced], :group), :time)
    @test parent(record.a) === parent(parent(record).a)
end
