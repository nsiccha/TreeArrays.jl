# ===================== TreeArray (array-backed) array interface =====================
# TreeData is deliberately not an AbstractArray (TreeNamedTuple / TreeRaggedArray aren't
# arrays either); only the array-backed TreeArray alias gets the basic array interface,
# delegating straight through to the backing array. TreeRaggedArray{P<:AbstractArray{<:TreeData}}
# is a strict subconstraint of TreeArray{P<:AbstractArray}, so these methods also apply to
# ragged values at the OUTER level (size/length -> outer count, getindex/iterate -> sub-trees) --
# intentional, sensible outer-level semantics, not a gap.
Base.size(X::TreeArray, args...) = size(parent(X), args...)
Base.length(X::TreeArray) = length(parent(X))
Base.ndims(X::TreeArray) = ndims(parent(X))
Base.eltype(T::Type{<:TreeArray}) = eltype(fieldtype(T, :parent))
Base.axes(X::TreeArray, args...) = axes(parent(X), args...)
Base.getindex(X::TreeArray, i...) = getindex(parent(X), i...)
Base.iterate(X::TreeArray, args...) = iterate(parent(X), args...)
Base.collect(X::TreeArray) = collect(parent(X))
# `Array(X)` extracts the dense backing as a plain `Array` -- the habitual spelling a
# consumer reaches for to feed an external numeric-array API (`MCMCDiagnosticTools.ess`/
# `rhat`, anything typed on `AbstractArray{<:Real,N}`). This does NOT make TreeData an
# array (it stays not-an-AbstractArray): it is a one-way EXTRACTION, exactly like
# `collect`/`parent`. Scoped to the array-backed leaf, it "works if it can" (parent ->
# dense Array) "and fails otherwise" (any other shape has no method -> a MethodError)
# -- user steer on snag treedata-array-o-f8d7994d. Zero-copy stays `parent(X)`; this and
# `collect` mirror each other (a copy), incl. the ragged outer-level semantics above.
Base.Array(X::TreeArray) = Array(parent(X))

# ===================== size / axes BY DIM NAME (decision 0jwqiy5) =====================
# `size(X, :draw)` / `axes(X, :draw)`: the dim-name twins of the positional forms, on every tree
# shape. A name this node carries as an AXIS answers from its own backing; a name that lives
# inside the children answers only if every child agrees (a ragged `:time` has no one length, and
# says so); a reduced or fixed dim has no length; an unknown name lists the dims that exist.
# `TreeArray` methods too: `size(::TreeArray, args...)` above would otherwise be ambiguous with
# the `TreeData` one for a Symbol argument.
Base.size(X::TreeData, nm::Symbol)  = _namedaxis(length, X, nm)
Base.size(X::TreeArray, nm::Symbol) = _namedaxis(length, X, nm)
Base.axes(X::TreeData, nm::Symbol)  = _namedaxis(identity, X, nm)
Base.axes(X::TreeArray, nm::Symbol) = _namedaxis(identity, X, nm)

# Compare lengths for size, index ranges for axes. Equally long children
# can have different origins, in which case only size has one answer.
function _namedaxis(f, X::TreeData, nm::Symbol)
    result = _findaxis(f, X, nm)
    result === nothing && throw(ArgumentError(
        "TreeArrays: no dim `:$nm` in this tree. Available dims: " * string(Tuple(_instancedimnames(X))) * "."))
    result
end

function _findaxis(f, X::TreeData, nm::Symbol)
    ds = TreeArrays.dims(X)
    i = findfirst(d -> name(d) === nm, ds)
    i === nothing && return _childaxis(f, X, nm)
    d = ds[i]
    _isaxis(d) || throw(ArgumentError("TreeArrays: `:$nm` is " *
        (meta(d).values === nothing ? "a reduced dim" : "a fixed dim (`$(meta(d).values)`)") *
        " here, not an axis, so it has no length."))
    _ownaxis(f, X, i, nm)
end
_ownaxis(f, X::TreeArray, i, nm) = f(axes(parent(X), i))
_ownaxis(f, X::TreeTuple, i, nm) = f(Base.OneTo(length(parent(X))))
function _ownaxis(f, X::TreeNamedTuple, i, nm)
    nm === name(outerdim(X)) && return f(Base.OneTo(length(parent(X))))
    inner = _innerdims(X)
    # Tuple mapping specializes each heterogeneous field before the agreement walk.
    ns = map(v -> _namedaxis(f, _aschild(v, inner), nm), values(parent(X)))
    _agreed(identity, ns, nm, "field")
end
_ownaxis(f, X::TreeData, i, nm) = throw(ArgumentError(
    "TreeArrays: `:$nm` is an axis of a scalar-backed tree, which has no length to report."))

_childaxis(f, X::TreeData, nm) = nothing
_childaxis(f, X::Union{TreeRaggedArray,TreeTuple}, nm) =
    _agreed(c -> _findaxis(f, c, nm), parent(X), nm, "child")
function _childaxis(f, X::TreeNamedTuple, nm)
    inner = _innerdims(X)
    _agreed(v -> _findaxis(f, _aschild(v, inner), nm), values(parent(X)), nm, "child")
end

function _agreed(f::F, children, nm, what) where F
    n1 = nothing
    firstchild = true
    mismatch = nothing
    absent = false
    # Finish the walk before reporting disagreement: a deeper invalid axis must
    # still throw, and a missing child takes precedence over differing lengths.
    for (j, child) in pairs(children)
        n = f(child)
        firstchild && (n1 = n; firstchild = false)
        absent |= isnothing(n)
        n != n1 && mismatch === nothing && (mismatch = (j, n))
    end
    if absent
        mismatch === nothing && return nothing
        throw(ArgumentError(
            "TreeArrays: `:$nm` is a dim of some children of this node but not of others, so it has no one length."))
    end
    mismatch === nothing && return n1
    j, n = mismatch
    if n isa AbstractUnitRange
        length(n) == length(n1) && throw(ArgumentError(
            "TreeArrays: `:$nm` has different indices across this node's children " *
            "($(what) 1: $n1, $(what) $j: $n). Read the axis per child."))
        n1, n = length(n1), length(n)
    end
    throw(ArgumentError("TreeArrays: `:$nm` differs in length across this node's children ($(what) 1: $n1, " *
        "$(what) $j: $n), so it has no one length. Read it per child (`size(parent(X)[j], :$nm)`)."))
end
