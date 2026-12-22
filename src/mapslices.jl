# ===================== mapslices =====================
# Reduce the named `dims`: apply `f` to each leftover-index slice, keep everything.
# `f` returns a TreeData (or a scalar). Reduced dims stay but become `sliced` (aggregated).
#
# `dims=` is foundALL (decision 1iy1r57): every requested name must exist somewhere in the tree
# (a typo throws -- from the TYPE where that proves it, falling back to an instance walk on a
# jagged tree, never standing down), and every branch reached must carry it (a heterogeneous-dims
# shape throws). The `missing` sentinel this used to return for an absent reduce-dim is RETIRED.
# Note `missing` still marks an UNLABELLED AXIS in `TreeDim(:draw)` -- an unrelated job that
# keeps the name (types.jl, dim_helpers.jl).

# Type-stable partition of `alldims` against the (type-level) reduce-dim set `want`, given
# the axis/ghost boundary `nax` (= ndims(parent(X))). Plain recursive tuple-peeling proved
# NOT to fold here once the axis/ghost boundary is actually crossed (verified empirically --
# 3+ element mixed axis/ghost tuples widen to a Union under Julia's inference; a uniform
# all-axis tuple folds fine by coincidence, which is why #1's original all-axis smoke test
# passed before this was checked against a ghost-bearing input like a chained reduction's
# result). `@generated` sidesteps recursion-depth inference limits entirely -- this is a
# SECOND genuine `@generated` spot beyond `_eachslice`, discovered empirically, not reflexive
# (flagged to the supervisor). Mirrors the original redaxes/keepaxes/keptdims/keptset/
# trailing semantics exactly: an axis dim named in `want` sets `found`; an axis dim not in
# `want` is kept; everything else (ghost dims, and axis dims being reduced) lands in
# `trailing`, sliced iff in `want`.
# shared staging-time (not @generated itself) iteration idiom for the `@generated` dims-
# tuple partitioners below: (position, element-type) pairs over a Tuple TYPE's parameters.
# A single combined N-way-bucket-with-transform combinator was considered (per review) and
# rejected -- `_splitdims`'s 4-way/`sliced()`-transform/`foundany`-flag shape, `_splitrecord`'s
# 3-way (a dim can be excluded from BOTH buckets), and `_exclude`'s plain 1-way filter don't
# share enough to justify passing a staged classifier-function through the @generated
# boundary; this loop-shape extraction is the honest amount of dedup without contorting any
# of the three into a worse shared abstraction.
_dimtypes(alldims::Type{<:Tuple}) = ((i, alldims.parameters[i]) for i in 1:length(alldims.parameters))

@generated function _splitdims(alldims::Tuple, ::Val{nax}, ::Val{want}) where {nax,want}
    keepidx = Int[]
    kept    = Expr[]
    trail   = Expr[]
    foundany = false
    for (i, d) in _dimtypes(alldims)
        isax   = i <= nax
        inwant = name(d) in want
        if isax && inwant
            push!(trail, :(sliced(alldims[$i])))
            foundany = true
        elseif isax
            push!(keepidx, i)
            push!(kept, :(alldims[$i]))
        elseif inwant
            push!(trail, :(sliced(alldims[$i])))
        else
            push!(trail, :(alldims[$i]))
        end
    end
    :(($(Tuple(keepidx)), ($(kept...),), ($(trail...),), $foundany))
end

# The one genuinely runtime-dims spot: eachslice(A; dims) needs the axis VALUES (not just
# their count) baked into a type parameter for `Slices`'s type to stay concrete. The Val
# lift (`ks` becomes `where`-bound) is enough for Base's own eachslice to see a literal.
@inline _eachslice(A::AbstractArray, ::Val{ks}) where ks = eachslice(A; dims=ks)

# ===================== fixed dims of pooled nodes =====================
# Pooling merges several nodes into one, and their fixed dims (a subject's `dose`) with them. A
# value they share still describes the result. A value they do not share describes none of it:
# the reduction ran over that dim too, so the dim is reduced, like the axis being pooled.
#
# Whether they agree is data, but the KIND of a dim is part of the tree's type, and siblings must
# share one layout. So the choice cannot be made where the nodes merge: pooling subjects within
# each study would leave `dose` fixed in one study and reduced in the next, a tree no table can
# read. Each merge records its answer in a `_Pooled` value instead, whose type is the same either
# way, and `_settle` makes one choice per dim for the whole result, on the way out of `mapslices`.
struct _Pooled{V}
    value::V        # the first node's
    agree::Bool     # do all pooled nodes carry it?
end
_ispooled(d::TreeDim) = meta(d).values isa _Pooled
_ispooled(::Type{T}) where {N,M,T<:TreeDim{N,M}} = fieldtype(M, :values) <: _Pooled

# The dims of the node that pools `els`, given the first one's `ds`. Every element has the same
# dim layout (`_assertgatherlayout`, `_assertpoolable`), so a dim is found by its position.
# `@generated` for the same reason as `_splitdims`; without fixed dims this is `ds` itself.
@generated function _pooleddims(els, ds::Tuple)
    any(((i, d),) -> _dimkind(d) === :fixed, _dimtypes(ds)) || return :ds
    out = [_dimkind(d) === :fixed ? :(_pooleddim(els, ds[$i], Val($i))) : :(ds[$i]) for (i, d) in _dimtypes(ds)]
    :(($(out...),))
end
function _pooleddim(els, d, ::Val{i}) where i
    v = meta(d).values
    TreeDim(name(d), _Pooled(v, all(el -> _sigmatch(meta(TreeArrays.dims(el)[i]).values, v), els)))
end

# ===================== coordinate-aware kernels (`coords=true`) =====================
# A kernel sees the DATA slice by default. `mapslices(f, X; dims, coords=true)` additionally
# hands it the COORDINATES of the axis being reduced -- what `trapz(t, y)` and `t[argmax(y)]`
# (AUC and tmax, the two standard non-compartmental PK summaries) need, and what the positional
# workarounds (`baseline = v[1]`, `Δ = v .- v[1]`) provably cannot express. Nothing here needs
# rectangularity: on a RAGGED axis each sub-tree already carries its own coordinate vector, and
# the binding below happens PER NODE, so every subject's kernel call sees ITS OWN grid -- which
# is also why "close over a shared constant" was never an answer for the ragged case.
#
# Opt-in is EXPLICIT here, never arity-sniffed. `hasmethod(f, (slice, coords))` is TRUE for
# generic Base functions that mean something else entirely with two arguments -- `maximum(f,
# itr)` exists, so an arity probe would answer `mapslices(maximum, X; dims=:time)` by calling
# `maximum(y, t)`, silently treating the data slice as a predicate. `@kernel` (kernel.jl) DOES
# infer the opt-in, safely, because it reads the literal argument list at macro-expansion time
# instead of guessing from a value.
#
# Mechanically the REQUEST travels as the kernel: `_NeedsCoords` marks it at the public entry
# and rides the whole recursion untouched -- including the ragged descent, which is precisely
# what gives each sub-tree its own coordinates -- and every node that actually reduces swaps it
# for a `_WithCoords` closure carrying THAT node's coordinates. So `_leafreduce`'s base case
# stays `f(sl)`: the gather loop, `_assemble` and the plain 1-arg path are unchanged and pay
# nothing (no flag threaded through the hot path, no branch at the leaf).
struct _NeedsCoords{F}
    f::F
end
struct _WithCoords{F,C}
    f::F
    coords::C
end
(g::_WithCoords)(sl) = g.f(sl, g.coords)

_wantcoords(f, ::Val{false}) = f
_wantcoords(f, ::Val{true})  = _NeedsCoords(f)

# A threaded loop copies the kernel per task (threading.jl); the coordinate wrappers carry no state
# of their own, so they copy whatever they wrap.
_taskcopy(g::_NeedsCoords) = _NeedsCoords(_taskcopy(g.f))
_taskcopy(g::_WithCoords)  = _WithCoords(_taskcopy(g.f), g.coords)

# The reduced AXIS dims at this node, in AXIS order -- which is exactly the order of the slice's
# own dimensions (Base's `Slices` preserves the order of the sliced dims), so the coordinate
# vectors line up positionally with what the kernel receives. `@generated` for the same reason
# as `_splitdims`/`_splitrecord`/`_exclude`: a mixed axis/ghost dims tuple does not fold under
# plain recursive peeling (see the note above `_splitdims`).
@generated function _reducedaxes(alldims::Tuple, ::Val{nax}, ::Val{want}) where {nax,want}
    keep = Expr[]
    for (i, d) in _dimtypes(alldims)
        i <= nax && name(d) in want && push!(keep, :(alldims[$i]))
    end
    :(($(keep...),))
end

# Coordinates come from the PUBLIC `coords` accessor (dim_helpers.jl), deliberately: a kernel
# and a consumer then read them through ONE definition with ONE error message. So an UNLABELLED
# axis refuses here for the same stated reason it refuses a direct `coords(d)` read -- passing
# `missing` through would be the retired absent-dim sentinel in a new costume, with the kernel
# computing `trapz(missing, y)` and returning a plausible-looking `missing`.
#
# ONE reduced axis -> the BARE coordinate vector, so the kernel is just `f(y, t)` (the
# overwhelmingly common shape, and exactly what `trapz`/`argmax` want). SEVERAL -> one vector
# per reduced axis, in slice-dim order: the slice is genuinely N-dimensional there, and a
# single flat vector could only lie about which coordinate belongs to which position.
_slicecoords(red::Tuple{<:TreeDim}) = coords(red[1])
_slicecoords(red::Tuple)            = map(coords, red)

_bindcoords(f, alldims, valnax, valwant) = f      # plain kernel: nothing to bind, no cost
_bindcoords(f::_NeedsCoords, alldims, valnax, valwant) =
    _WithCoords(f.f, _slicecoords(_reducedaxes(alldims, valnax, valwant)))

# A POOLED straddle concatenates every leaf's slice into one bag (`_pooledstraddle` below), so
# no single axis's coordinate vector lines up with it -- a pooled (draw x chain) bag has draw-
# AND-chain positions, not one coordinate per element. Refuse by name rather than invent an
# alignment (16fwcnx / 1iy1r57: never answer with a plausible-looking value).
_refusecoords(f, want) = nothing
_refusecoords(::_NeedsCoords, want) = throw(ArgumentError(
    "cannot hand a kernel axis coordinates (`coords=true`) while POOLING dims " * string(want) *
    " across a ragged boundary: the pooled bag concatenates every leaf's slice, so no single axis's " *
    "coordinate vector lines up with it. Reduce the coordinate-bearing dim on its own first " *
    "(`coords=true` works there), then pool the result."))

# Shared "found the axis" bookkeeping for TreeArray/TreeRaggedArray: which parent-array
# positions are being reduced vs kept, and the ghost dims left behind for the reduced ones.
# Returns `nothing` when `want` doesn't hit a real axis here -> the caller decides what that
# means (a true leaf -> sentinel/idempotent re-slice; an intermediate node -> recurse deeper
# into each element).
function _reduceouter(f, X, valwant::Val{want}, threads::Bool, align) where want
    alldims = TreeArrays.dims(X)
    n_ax    = ndims(parent(X))
    @assert all(_isaxis, alldims[1:n_ax]) "_reduceouter assumes the first $n_ax dims of $(typeof(X)) are exactly the parent array's axes, positionally, in order; got a non-axis dim at position $(findfirst(!_isaxis, alldims[1:n_ax])) (dims = $(map(name, alldims)))"
    keepaxes, keptdims, trailing, foundany = _splitdims(alldims, Val(n_ax), valwant)
    foundany || return nothing
    # AFTER `foundany`: a branch that reduces nothing here must not bind (and must not demand
    # coordinates from) an axis it isn't touching -- the ragged recursion re-enters per element.
    g = _bindcoords(f, alldims, Val(n_ax), valwant)
    outs = isempty(keepaxes) ? _leafreduce(g, parent(X), threads, align) :
        _tmap((gk, sl) -> _leafreduce(gk, sl, threads, align), g, _eachslice(parent(X), Val(keepaxes)), length(parent(X)), threads)
    _assemble(outs, keptdims, trailing)
end

# The gather-reduction: reduce an OUTER axis of a nested result by pushing it down to the
# leaves (pure index arithmetic on `sl`, a gathered slice along that axis -- nothing
# materialized) and recursing. Record (NamedTuple- or Tuple-keyed) -> recurse per key.
# Array-backed leaf -> recurse per position, building a NEW nested array (never
# flattened/stacked -- a chained reduction stays a tree of arrays all the way down).
# Scalar-backed leaf -> no inner positions to preserve; the outer reduction replaces the
# leaf outright (mirrors the plain-array base case below). Plain array leaf -> apply the
# kernel directly; this base case is also what a dense TreeArray reduction needs, so
# `_reduceouter` routes all shapes through `_leafreduce` uniformly.

# TreeNamedTuple (named fields) and TreeTuple (positional fields) are both "keyed, axis-
# bearing" records and walk the identical gather-by-key / recurse / reassemble shape; only
# how keys are read and how the container is rebuilt differs. Record names are
# part of the type. Carry each one into the inner map so a field with a
# different element type does not widen the other fields' reductions.
_fieldkeys(p::NamedTuple) = map(Val, keys(p))
_fieldkeys(p::Tuple) = keys(p)
_reassemble(::NamedTuple{ks}, fields) where ks = NamedTuple{ks}(fields)
_reassemble(::Tuple, fields)                   = Tuple(fields)
_leafmeta(proto::TreeNamedTuple, ds=TreeArrays.dims(proto)) = (;dims = ds, outer_dim = outerdim(proto))
# a TreeTuple leaf never carries an `outer_dim` (positional fields have no naming axis to
# record); if a future path builds a TreeTuple WITH one, this drops it silently -- widen
# this method (not a bespoke special case) if that ever becomes real.
_leafmeta(proto::TreeTuple, ds=TreeArrays.dims(proto)) = (;dims = ds)
# Wrap the results gathered at each kept position. Scalar leaves reduce to scalar trees that carry
# the leaves' dims. If those are all reduced they say the same at every position, so the node
# carries them and the numbers stay a plain numeric array. A fixed dim can differ by position (each
# subject's `dose`), so then every position keeps its own tree, as array leaves do.
_gathered(vals, m) = TreeData(_refuserecords(vals), m)
_gathered(vals::AbstractArray{T}, m) where T<:TreeData{<:Number} = _gathered(vals, m, _reducedonly(T))
_gathered(vals, m, ::Nothing) = TreeData(vals, m)
function _gathered(vals, m, ghosts::Tuple)
    _, axs, rest, _ = _splitdims(m.dims, Val(ndims(vals)), Val(()))
    TreeData(map(parent, vals), merge(m, (; dims = (axs..., _exclude(ghosts, Val(map(name, m.dims)))..., rest...))))
end
# The dims of a tree type whose dims are all reduced, else `nothing`. Read off the type, so the
# storage of a result never depends on its values.
@generated function _reducedonly(::Type{T}) where T<:TreeData
    isconcretetype(T) && all(d -> _dimkind(d) === :ghost, _alldimsof(T)) || return nothing
    :(($(map(d -> :(TreeDim($(QuoteNode(name(d))), nothing)), _alldimsof(T))...),))
end

# Reducing an axis of length 0 whose elements are THEMSELVES TreeData: the gather has no
# leaf to push `f` into, and no prototype to rebuild the node's structure from. Unlike a
# zero-length NUMERIC slice (which `f` handles itself -- `nanquantile` of an empty slice is
# NaN, by NaNStatistics' convention), there is no value to invent here without a design
# call. Say so, instead of a bare `BoundsError` from `first` (snag: empty/zero-leaf).
_emptyreduce(sl) = error("TreeArrays: cannot reduce a length-0 axis whose elements are TreeData (got a $(typeof(sl)) of $(length(sl))) -- there is no leaf to push the reduction into. Reduce a dim of the LEAVES instead, and keep the empty axis (it melts to zero rows).")

function _gatherfields(f, els, proto, threads::Bool, align)
    # A tuple with an axis is also a labelled sequence (e.g. quantile levels),
    # not just positional fields. Keep the tuple fast path when labels agree;
    # otherwise use the same label alignment as array-backed leaves.
    if proto isa TreeTuple && any(_isaxis, TreeArrays.dims(proto))
        _conformable(els, proto, align) || return _alignedgather(f, els, proto, threads, align)
    end
    ks = _fieldkeys(parent(proto))
    fields = map(k -> _leafreduce(f, map(el -> _fieldleaf(el, k), els), threads, align), ks)
    pooled = _leafmeta(proto, _pooleddims(els, TreeArrays.dims(proto)))
    TreeData(_reassemble(parent(proto), fields), _recordmeta(pooled, fields, align))
end
# A record leaf's field is either a TreeData (it knows its own dims) or a RAW backing value. A raw
# numeric ARRAY field shares the record's inner axes, so it is gathered as a child leaf over those
# axes -- exactly as `_mapslices(::TreeNamedTuple)` wraps it (`_aschild`) -- and the gather below
# then reduces it position by position. Gathering the raw arrays themselves handed the kernel a
# Vector of whole arrays: `mean` averaged them elementwise by accident and every other kernel
# failed (`quantile` threw `convert(Float64, ::Array)`). Raw scalars (a reduced record's fields)
# stay raw: one scalar per leaf is already the slice the kernel wants.
_fieldleaf(el, k) = parent(el)[k]
_fieldleaf(el::TreeNamedTuple, ::Val{k}) where k = _wrapfield(parent(el)[k], el)
_wrapfield(v, el) = v
_wrapfield(v::AbstractArray{<:Number}, el) = _aschild(v, _innerdims(el))
# The record's own dims are its prototype's -- unless `align=` re-labelled an inner axis in the
# fields, in which case the record must carry the fields' aligned axis, not leaf 1's labels.
_recordmeta(m, fields, ::Nothing) = m
function _recordmeta(m, fields, ::Symbol)
    i = findfirst(x -> x isa TreeData, fields)
    i === nothing && return m
    fd = TreeArrays.dims(fields[i])
    merge(m, (; dims = map(d -> _alignedtwin(d, fd), m.dims)))
end
_alignedtwin(d, fd) = (j = findfirst(e -> name(e) === name(d) && _isaxis(e), fd);
                       _isaxis(d) && j !== nothing ? fd[j] : d)
# `sl` is indexed once per ELEMENT here, never once per element per inner position. The
# distinction is invisible for an `Array` parent (`sl[j]` is a load) but decides the cost of a
# LAZY parent -- `TreeRaggedArray`'s `P<:AbstractArray{<:TreeData}` admits an index-backed array
# that BUILDS each leaf on `getindex`, and the earlier inner-major form (`map(el -> parent(el)[i],
# sl)` under `map(i -> ..., CartesianIndices(p))`) re-walked `sl` for every inner position, so it
# rebuilt each leaf `length(p)` times. A leaf's byte size is proportional to `length(p)`, so that
# made a lazy outer axis pathological in exactly the regime that motivates one (measured:
# n_inner=20_000, n_boot=8 -> 160_001 leaf builds / 4.99 s, vs 8 / 0.003 s here).
# TRADEOFF, deliberate: `ps` pins every leaf's backing array for the duration, so peak memory is
# the whole outer axis. Holding one leaf live at a time instead is only possible when `f` is an
# incremental accumulator; a slice kernel like `quantile` needs the full gathered slice per inner
# position, so its peak is irreducible. Nothing is stacked or pivoted -- `ps` holds the parents'
# own arrays, not a combined copy -- so the no-eager-restructuring invariant is intact.
_leafreduce(f, sl::AbstractArray{<:TreeData}, threads::Bool, align) = begin
    isempty(sl) && _emptyreduce(sl)   # BEFORE `collect`: there is no `proto` to read
    els = collect(sl)   # the one and only pass over `sl`
    proto = first(els)
    _assertgatherlayout(els, proto)
    proto isa Union{TreeNamedTuple,TreeTuple} && return _gatherfields(f, els, proto, threads, align)
    p = parent(proto)
    # scalar leaf: reduce directly, no positions. The leaves' dims describe the result too.
    p isa AbstractArray || return _scalarleaf(_leafreduce(f, map(parent, els), threads, align),
        _pooleddims(els, TreeArrays.dims(proto)))
    # `els`, never `sl`: re-walking a lazy outer axis is exactly the cost `fcb3f9a` removed.
    _conformable(els, proto, align) || return _alignedgather(f, els, proto, threads, align)
    ps = map(parent, els)
    # every inner position is an independent gathered slice: threadable like `_reduceouter`'s map
    inds = CartesianIndices(p)
    vals = _tmap(f, inds, length(p) * length(ps), threads) do fk, i
        pos = _ordinal(inds, i)
        _leafreduce(fk, map(P -> _atposition(P, pos), ps), threads, align)
    end
    _gathered(vals, merge(meta(proto), (; dims = _pooleddims(els, TreeArrays.dims(proto)))))
end
_leafreduce(f, sl::AbstractArray, threads::Bool, align) = f(sl)

# A leaf that held one number keeps its dims on the reduced number (`draw` and `time` from an
# earlier reduction, a `dose`). Without dims it stays a plain number.
_scalarleaf(out, ::Tuple{}) = out
_scalarleaf(out, ds::Tuple) = _assemble(out, (), ds)

# Equal lengths and labels do not imply equal axes: a :time leaf must never
# pool positionally with a :dose leaf. Check layout before label alignment too;
# align= changes coordinates, not dimension names or record fields.
_gatherlayout(x::TreeData) = (_dimlayout(x), _gatherkeys(x))
_gatherkeys(::TreeData) = nothing
_gatherkeys(x::TreeNamedTuple) = (_recname(x), keys(parent(x)))
_gatherkeys(x::TreeTuple) = any(_isaxis, dims(x)) ? :tuple_axis : length(parent(x))
function _assertgatherlayout(els, proto)
    ref = _gatherlayout(proto)
    for (j, el) in enumerate(els)
        _gatherlayout(el) == ref || throw(ArgumentError(
            "TreeArrays: cannot gather leaf $j with a different dim structure or record fields " *
            "than leaf 1. Outer reductions require one shared layout, including with align=."))
    end
    nothing
end

# The gather above keeps the first leaf's axes, matching positions even if other leaves
# use a different index origin. So it is only meaningful when every leaf has the
# same SIZE (else it reads the wrong cells out of the longer leaves and drops their tails) AND the
# same LABELS on every axis (else position k pools different labels -- subject 1's t = 1.0 with
# subject 2's t = 1.5 -- under leaf 1's label: a plausible-looking wrong answer with no error).
# The size check is the original `_assertconformable`; the label check closes the second hole,
# with the same agreement rule the pooled straddle already uses (`_poolcoordsagree`).
_gathersize(p::AbstractArray) = size(p)
_gathersize(p::Tuple) = (length(p),)

const _ALIGNHINT = "Pass `align = :union` (pool, at every label any leaf carries, the leaves that carry " *
    "it) or `align = :intersect` (keep only the labels every leaf carries) to pool by label"

# Return false only when the caller can realign. Otherwise report the
# offending leaf at the first mismatch without walking the leaves again.
function _conformable(els, proto, align)
    shape = _gathersize(parent(proto))
    d1 = TreeArrays.dims(proto)
    for (j, el) in enumerate(els)
        q = parent(el)
        if !(q isa Union{AbstractArray,Tuple} && _gathersize(q) == shape)
            align === nothing || return false
            got = q isa Union{AbstractArray,Tuple} ? string(_gathersize(q)) : "a scalar leaf"
            throw(DimensionMismatch(
                "cannot reduce the outer axis of a ragged tree whose leaves are not conformable: " *
                "leaf 1 has size " * string(shape) * " but leaf " * string(j) * " has " * got * ". " *
                "Collapse the ragged inner axis first (e.g. `mapslices(f, X; dims=:time)`), then " *
                "reduce the outer axis. " * _ALIGNHINT * "."))
        end
        dq = TreeArrays.dims(el)
        for a in eachindex(shape)
            _poolcoordsagree(meta(dq[a]).values, meta(d1[a]).values) && continue
            align === nothing || return false
            throw(DimensionMismatch(
                "cannot reduce the outer axis of a ragged tree whose leaves are not conformable: " *
                "leaf " * string(j) * " labels its `:" * string(name(d1[a])) * "` axis differently from " *
                "leaf 1, so pooling position by position would mix different `:" * string(name(d1[a])) *
                "` values under leaf 1's labels. " * _ALIGNHINT * ", or collapse `:" *
                string(name(d1[a])) * "` first."))
        end
    end
    true
end

# align=:union / :intersect: pool, per output label (combination), the leaves that carry it.
function _alignedgather(f, els, proto, threads::Bool, align::Symbol)
    p1  = parent(proto)
    nd  = length(_gathersize(p1))
    # _assertgatherlayout has already checked dimension names and kinds.
    for (j, el) in enumerate(els)
        q = parent(el)
        q isa Union{AbstractArray,Tuple} && length(_gathersize(q)) == nd || throw(ArgumentError(
            "cannot align the leaves of a ragged tree (align=:" * string(align) * "): leaf " * string(j) *
            " is " * (q isa Union{AbstractArray,Tuple} ? "rank-" * string(length(_gathersize(q))) : "not axis-backed") *
            " where leaf 1 is rank-" * string(nd) * ". Aligning needs every leaf at the same rank."))
    end
    plan = ntuple(a -> _alignaxis(map(el -> TreeArrays.dims(el)[a], els),
                                  map(el -> _gathersize(parent(el))[a], els), align), nd)
    contributors = _contributors(plan, length(els), align)
    ps   = map(parent, els)
    T    = mapreduce(eltype, promote_type, ps)
    inds = _alignedindices(plan, axes(p1))
    multi = ndims(els) > 1   # several reduced outer axes: a subset of leaves is no longer a grid
    vals = _tmap(f, inds, sum(length, ps), threads) do fk, i
        I = _ordinal(inds, i)
        rows = _atlabel(contributors, I)
        vs = T[_atposition(ps[j], _localidx(loc, I)) for (j, loc) in rows]
        _leafreduce(_coordsubset(fk, rows, multi), vs, threads, align)
    end
    d1 = _pooleddims(els, TreeArrays.dims(proto))
    _gathered(vals, merge(meta(proto), (; dims = (map(first, plan)..., d1[nd+1:end]...))))
end

# A `coords=true` kernel reducing the outer axis was bound to that axis's labels (`_bindcoords`).
# Under `align=` only some leaves contribute at an output position, so the kernel must see THEIR
# labels, in the same order as the values it receives -- never the full axis.
_coordsubset(f, rows, multi::Bool) = f
function _coordsubset(g::_WithCoords, rows, multi::Bool)
    multi && throw(ArgumentError(
        "cannot hand a kernel axis coordinates (`coords=true`) while aligning a ragged tree reduced " *
        "over several outer axes at once: the leaves that carry a label no longer form a grid. " *
        "Reduce one outer axis at a time."))
    _WithCoords(g.f, [_atposition(g.coords, j) for (j, _) in rows])
end

# ===================== `dims=` is foundALL, not foundany (decision 1iy1r57) =====================
# `dims=` used to mean "reduce whichever of these names I find here" -- `_splitdims`'s flag is
# literally `foundany`. So a name that resolved NOWHERE reduced nothing and yielded the `missing`
# sentinel: a typo'd dim produced a plausible-looking result rather than an error. A single
# Symbol hid it behind `missing`; a collection made it observable, since the typo's siblings
# reduced normally and the result *looked* reduced. That is precisely what decision 16fwcnx
# forbids -- "under no circumstances silently return a potentially-valid-looking value".
#
# Decidable from the TYPE alone: every dim name is a `TreeDim{N}` type parameter. The walk
# reports `complete = false` at a non-concrete boundary (a JAGGED nesting hides its children's
# names), so the type alone cannot PROVE absence there. The walk never guesses: an incomplete
# result sends the caller to the instance (`_absentdims` below).
#
# `keep` selects the dims to name: all of them here, the pooled ones for `_settle` below.
_alldimnames(::Type{T}, keep=Returns(true)) where T<:TreeData = begin
    isconcretetype(T) || return ((), false)          # jagged: cannot see through, cannot prove absence
    own = map(name, filter(keep, _alldimsof(T)))
    cnames, complete = _childdimnames(fieldtype(T, :parent), keep)
    ((own..., cnames...), complete)
end
_childdimnames(::Type{P}, keep) where P<:AbstractArray{<:TreeData}        = _alldimnames(eltype(P), keep)
_childdimnames(::Type{P}, keep) where P<:Tuple{TreeData,Vararg{TreeData}} = _alldimnames(eltype(P), keep)
_childdimnames(::Type{P}, keep) where P<:TreeData                         = _alldimnames(P, keep)   # bookkeeping wrapper
_childdimnames(::Type{P}, keep) where P<:NamedTuple = begin               # a record: union over its fields
    acc, complete = (), true
    for i in 1:fieldcount(P)
        F = fieldtype(P, i)
        nms, ok = F <: TreeData ? _alldimnames(F, keep) : ((), true)
        acc = (acc..., nms...)
        complete &= ok
    end
    (acc, complete)
end
_childdimnames(::Type{P}, keep) where P<:AbstractArray = ((), true)       # dense leaf
_childdimnames(::Type{P}, keep) where P<:Tuple         = ((), true)
_childdimnames(::Type{P}, keep) where P                = ((), true)       # scalar leaf

# The INSTANCE always knows its own dims, even where the type does not. Only walked when the
# type walk came back incomplete AND a name looked absent -- i.e. a jagged tree with a
# suspected typo. Never on the hot path.
_instancedimnames(X::TreeData, keep=Returns(true)) = (acc = Symbol[]; _collectdimnames!(acc, X, keep); acc)
function _collectdimnames!(acc, X::TreeData, keep)
    for d in TreeArrays.dims(X); keep(d) && push!(acc, name(d)); end
    _collectchildnames!(acc, parent(X), keep)
end
_collectchildnames!(acc, p::AbstractArray{<:TreeData}, keep) = (for el in p; _collectdimnames!(acc, el, keep); end; acc)
_collectchildnames!(acc, p::Tuple{Vararg{TreeData}}, keep)   = (for el in p; _collectdimnames!(acc, el, keep); end; acc)
_collectchildnames!(acc, p::NamedTuple, keep) = (for v in values(p); v isa TreeData && _collectdimnames!(acc, v, keep); end; acc)
_collectchildnames!(acc, p::TreeData, keep)   = _collectdimnames!(acc, p, keep)   # bookkeeping wrapper
_collectchildnames!(acc, p::AbstractArray, keep) = acc                      # dense leaf
_collectchildnames!(acc, p::Tuple, keep)         = acc
_collectchildnames!(acc, p, keep)                = acc                      # scalar leaf

# `@generated`, so the common case folds away at compile time: a correct `dims=` on a concrete
# tree costs nothing at runtime.
@generated function _absentnames(::Type{T}, ::Val{want}) where {T<:TreeData, want}
    names, complete = _alldimnames(T)
    absent = Tuple(filter(nm -> !(nm in names), collect(want)))
    :(($(absent), $(complete), $(Tuple(unique(names)))))
end

# The assert NEVER stands down. An earlier cut skipped the check whenever the type walk was
# incomplete, reasoning that absence could not be *proven* through a jagged boundary. That left
# a silent wrong answer: `dims=(:draw, :drwa)` on a jagged tree reduced `:draw`, dropped the
# typo, and returned a plausible result. Absence is always provable -- just not always from the
# type. Fall back to the instance rather than let a typo through (user, 2026-07-10: "always fail
# loudly instead of doing something unexpected").
#
# `_absentdims` is that decision, shared by every foundALL check (`dims=` here, `selectdim`'s
# axis lookup): the names in `want` that exist nowhere in `X`, and the names `X` does carry.
@inline function _absentdims(X::TreeData, ::Val{want}) where want   # inlined: a correct concrete call still folds away
    absent, complete, have = _absentnames(typeof(X), Val(want))
    (isempty(absent) || complete) && return (absent, have)
    seen = Tuple(unique(_instancedimnames(X)))     # jagged: the type hid some names, the tree has them
    (Tuple(filter(nm -> !(nm in seen), collect(want))), seen)
end

@noinline function _assertdimsexist(X::TreeData, ::Val{want}) where want
    absent, have = _absentdims(X, Val(want))
    isempty(absent) && return nothing
    error("TreeArrays: dims=$(want) names " *
          (length(absent) == 1 ? "a dim that exists" : "dims that exist") *
          " nowhere in this tree: $(absent). Available dims: $(have). " *
          "`dims=` is foundALL -- a name that resolves nowhere is a typo, not an empty reduction.")
end

# ===================== `_settle`: one choice per pooled fixed dim =====================
# Replace every `_Pooled` value (`_pooleddims` above) in a finished reduction: a dim that every
# merge agreed on keeps its values, any other is reduced throughout. The names come from the type
# where it shows them, so a result that pooled no fixed dim is returned as is, and one that
# pooled a single fixed dim infers as two result types.
@generated function _poolednames(::Type{T}) where T<:TreeData
    names, complete = _alldimnames(T, _ispooled)
    :(($(map(Val, Tuple(unique(names)))), $complete))
end
function _settle(X::TreeData)
    names, complete = _poolednames(typeof(X))
    _settle(X, complete ? names : map(Val, Tuple(unique(_instancedimnames(X, _ispooled)))))
end
_settle(X, ::Tuple{}) = X
_settle(X, names::Tuple) = _settle(
    _agrees(X, names[1]) ? _settled(X, names[1], Val(true)) : _settled(X, names[1], Val(false)),
    Base.tail(names))

const _TreeParts = Union{AbstractArray{<:TreeData},Tuple,NamedTuple}
_agrees(X::TreeData, nm::Val) = all(d -> _agrees(d, nm), dims(X)) && _agrees(parent(X), nm)
_agrees(d::TreeDim{N}, ::Val{N}) where N = (v = meta(d).values; !(v isa _Pooled) || v.agree)
_agrees(d::TreeDim, ::Val) = true
_agrees(p::_TreeParts, nm::Val) = all(x -> _agrees(x, nm), p)
_agrees(x, ::Val) = true

_settled(X::TreeData, nm::Val, keep::Val) = TreeData(_settled(parent(X), nm, keep),
    merge(meta(X), (; dims = map(d -> _settled(d, nm, keep), dims(X)))))
_settled(d::TreeDim{N}, ::Val{N}, keep::Val) where N = _settleddim(d, meta(d).values, keep)
_settled(d::TreeDim, ::Val, ::Val) = d
_settled(p::_TreeParts, nm::Val, keep::Val) = map(x -> _settled(x, nm, keep), p)
_settled(x, ::Val, ::Val) = x
_settleddim(d, v::_Pooled, ::Val{true}) = TreeDim(name(d), v.value)
_settleddim(d, ::_Pooled, ::Val{false}) = sliced(d)
_settleddim(d, v, ::Val) = d

"""
    mapslices(f, X::TreeData; dims, coords=false, threads=false, align=nothing)

Apply `f` to each slice along the named dimensions and return a [`TreeData`](@ref).
`dims` is a symbol or a collection of symbols. The function returns a scalar
(to collapse the dimensions) or a tree (to introduce an output axis or record).
Wrap a named-tuple result with `TreeData(name => result)`. Reduced dimensions
remain in metadata but no longer contribute array axes. Pooling trees keeps a
fixed dimension that they all share, such as a common `dose`. One whose value
differs between trees pooled into the same result is reduced as well, in every
part of the result.
Reductions act on each record field independently. Each field must carry all
requested dimensions, including any already reduced to metadata. Naming the
record's field axis in `dims` raises an `ArgumentError`, even alongside a
reducible dimension.

For one labelled dimension, `coords=true` passes its coordinate vector as a
second argument to `f`. An unlabelled dimension cannot supply coordinates.

Inner reductions visit each ragged leaf independently. An outer reduction
requires compatible kept axes. `align=:union` matches every coordinate present
in any leaf, using only available contributors; `align=:intersect` retains
coordinates present in all leaves. Neither interpolates. Pooling outer and
inner dimensions together requires array-backed leaves and reduction of all
outer axes; select a record field before pooling.

`threads=true` permits concurrent evaluation of independent slices. Kernels
must be thread-safe and must not mutate input slices. Threaded reducers may
retain scratch buffers per task. A missing dimension raises an error.
"""
Base.@constprop :aggressive function Base.mapslices(f, X::TreeData; dims, coords::Bool=false, threads::Bool=false, align=nothing)
    valwant = Val(_dimnames(dims))
    _checkalign(align)
    _assertdimsexist(X, valwant)   # a typo, before any structural check can mistake it for a shape
    _settle(_mapslices(_wantcoords(f, Val(coords)), X, valwant, threads, align))
end
function _mapslices(f, X::TreeArray, valwant::Val{want}, threads::Bool, align) where want
    _checkcoverage(TreeArrays.dims(X), want)
    r = _reduceouter(f, X, valwant, threads, align)
    isnothing(r) || return r
    _reslice(X, want)
end

# Existence in the whole tree does not imply coverage of a branch. Check
# before invoking the kernel, even if a different requested axis is live.
function _checkcoverage(ds, want)
    have = map(name, ds)
    all(in(have), want) || _missingdims(nothing, want, filter(!in(have), want))
end
@noinline function _missingdims(field, want, absent)
    whereat = field === nothing ? "this branch" : "record field `:$field`"
    throw(ArgumentError("TreeArrays: cannot reduce dims=$want on $whereat. " *
        "Missing $(absent) in a heterogeneous-dims shape. Reduce dimensions shared by " *
        "all fields or reduce the fields separately."))
end
_reslice(X, want) = TreeData(parent(X), map(d -> name(d) in want ? sliced(d) : d, dims(X))...)
function _mapslices(f, X::TreeData{<:Number}, ::Val{want}, threads::Bool, align) where want
    _checkcoverage(dims(X), want)
    _reslice(X, want)
end

# Partition a TreeNamedTuple's dims into (inner, ghosts) at compile time: `rec` (the field-
# enumerating axis) is excluded from BOTH -- it's handled separately via `outer_dim`, not
# passed down to children nor carried as a ghost. Same proven shape/reasoning as `_splitdims`
# (a mixed axis/non-axis partition over a heterogeneous tuple) -- `@generated`.
@generated function _splitrecord(alldims::Tuple, ::Val{recname}) where recname
    inner  = Expr[]
    ghosts = Expr[]
    for (i, d) in _dimtypes(alldims)
        if _isaxis(d)
            name(d) == recname || push!(inner, :(alldims[$i]))
        else
            push!(ghosts, :(alldims[$i]))
        end
    end
    :(($(inner...),), ($(ghosts...),))
end

# Drop any ghost already covered by `have` (the sample field's own dims) -- same shape as
# `_splitrecord`/`_splitdims`, `@generated`.
@generated function _exclude(ghosts::Tuple, ::Val{have}) where have
    keep = Expr[]
    for (i, d) in _dimtypes(ghosts)
        name(d) in have || push!(keep, :(ghosts[$i]))
    end
    :(($(keep...),))
end

# A prior reduction can leave its metadata on the container alone. Only
# remove a requested name if it is already accounted for there and absent
# below. Never skip a live axis on the strength of another field's metadata.
function _fieldwant(child, field, ghosts, valwant::Val{want}) where want
    absent, _ = _absentdims(child, valwant)
    isempty(absent) && return valwant
    missing = filter(!in(map(name, ghosts)), absent)
    isempty(missing) || _missingdims(field, want, missing)
    Val(filter(!in(absent), want))
end

function _mapslices(f, X::TreeNamedTuple, valwant::Val{want}, threads::Bool, align) where want
    rec  = outerdim(X)
    name(rec) in want && throw(ArgumentError(
        "TreeArrays: cannot reduce record field axis $(repr(name(rec))) in dims=$want. " *
        "Choose dimensions within the fields to reduce each field independently."))
    inner, ghosts = _splitrecord(TreeArrays.dims(X), Val(name(rec)))   # rec enumerates the fields, not an inner axis
    fields = map(keys(parent(X)), values(parent(X))) do field, v
        child = _aschild(v, inner)
        wanted = _fieldwant(child, field, ghosts, valwant)
        wanted === Val(()) ? child : _mapslices(f, child, wanted, threads, align)
    end
    newfields = NamedTuple{keys(parent(X))}(fields)
    sample = first(newfields)
    have   = map(name, TreeArrays.dims(sample))
    extra  = _exclude(ghosts, Val(have))
    TreeData(newfields, (;dims = (TreeArrays.dims(sample)..., extra..., rec), outer_dim = rec))
end

function _mapslices(f, X::TreeRaggedArray, valwant::Val{want}, threads::Bool, align) where want
    _isstraddle(X, valwant) && return _pooledstraddle(f, X, valwant, threads, align)   # outer axis + named leaf-inner dims: pool
    r = _reduceouter(f, X, valwant, threads, align)
    isnothing(r) || return r
    # Metadata from an earlier reduction can live above the child axes.
    innerwant = Val(filter(!in(map(name, dims(X))), want))
    innerwant === Val(()) && return X
    TreeData(_mapchildren(f, parent(X), innerwant, threads, align), meta(X))
end

function _mapchildren(f::F, xs, wanted::Val, threads, align) where F
    # No first child to establish the output schema. Infer the child call
    # directly: nested map inference can otherwise widen an empty branch to Any.
    if isempty(xs)
        T = Base.promote_op(_mapslices, F, eltype(xs), typeof(wanted), Bool, typeof(align))
        return similar(xs, T)
    end
    map(el -> _mapslices(f, el, wanted, threads, align), xs)
end

# A TreeTuple is the POSITIONAL twin of TreeRaggedArray: a `map(f, ::TreeDim)` container (sweeps.jl)
# whose elements are themselves TreeData, with the swept axis stored in `dims`. It differs from the
# ragged form only in the PARENT (a Tuple, not an Array) -- deliberate, so heterogeneously-shaped
# children keep their concrete types. So reducing a dim that lives INSIDE the positional children
# recurses per position and REBUILDS a Tuple (preserving that typing), exactly as the ragged form
# rebuilds an Array. Reducing (or straddling) the OUTER positional axis -- pooling across positional
# records -- is the same operation the ragged machinery already implements; collecting the Tuple to
# a Vector (which references the children, never copies their backing) delegates to it rather than
# duplicating `_reduceouter` / `_pooledstraddle` for a Tuple parent. A scalar-tuple LEAF has only
# its outer axis, so that same delegation reduces it as a dense array. (snag nanquantile-tree.)
function _mapslices(f, X::TreeTuple, valwant::Val{want}, threads::Bool, align) where want
    any(nm -> nm in map(name, TreeArrays.dims(X)), want) &&
        return _mapslices(f, TreeData(collect(parent(X)), meta(X)), valwant, threads, align)   # outer/straddle: reuse the ragged path
    TreeData(map(el -> _mapslices(f, el, valwant, threads, align), parent(X)), meta(X))   # inner-only: recurse per position, keep the Tuple
end

# A `dims=` that names BOTH this ragged node's outer axis AND a dim living inside its leaves is a
# STRADDLE. The plain gather-loop cannot serve it directly -- it pools along the outer axis at FIXED
# inner positions, so it would reduce the outer axis and leave the named inner one a LIVE axis
# (`foundany`, not `foundall`: a silent under-reduction). But the straddle is a real, well-defined
# operation, not a caller mistake: it is exactly what the DENSE reduce
# `TreeData(arr, :draw,:chain,:param=>…); dims=(:draw,:chain)` already computes -- `eachslice` over the
# KEPT axes hands the kernel the whole pooled (draw x chain) slice per kept index (see the pooled-reduce
# testset). The only reason a ragged nesting couldn't was that it was UNIMPLEMENTED. `_pooledstraddle`
# implements it as a STREAMING pooled gather (peak = ONE kept-index's pooled slice; the per-leaf backing
# arrays are referenced, never copied or stacked), so a consumer holding per-chain @mmap'd matrices as a
# `(chain -> (draw,param))` tree pools across chains WITHOUT an eager `hcat` into a dense block. A
# purely-inner reduce never reaches here (the recursion in `_mapslices` handles it).
#
# Every name compared here is a type parameter, so the answer is decided per TYPE, at compile time
# (`@generated`, as `_absentnames` is). As a runtime `Bool` it left both of `_mapslices`'s paths
# live, and a pooled `mean(chains; dims=(:draw, :chain))` inferred as the Union of the straddle's
# result and the outer gather's (the "two-shape union" of the 0.2.6 audit).
_isstraddle(X::TreeRaggedArray, valwant::Val) = _isstraddle(typeof(X), valwant)
@generated function _isstraddle(::Type{X}, ::Val{want}) where {X<:TreeRaggedArray, want}
    names = map(name, _alldimsof(X))
    outer = names[1:ndims(fieldtype(X, :parent))]
    any(nm -> nm in outer, want) || return false           # outer axis not reduced here: not a straddle
    any(nm -> !(nm in names), want)                        # ...and some named dim lives inside the leaves
end

# Pool this ragged node's OUTER axis together with the named LEAF-INNER dims, keeping the un-named inner
# axes. v1 served a single-level ragged nesting of CONFORMABLE, array-backed leaves, with EVERY outer
# axis reduced; v2 (todo 1ynv0r4) drops the full-conformability demand -- a REDUCED inner axis may
# differ in length per leaf (concatenating the per-leaf slices into one bag is exactly what pooling
# means) -- and keeps the loud refusals for everything else: a KEPT outer axis, record/tuple/
# doubly-ragged leaves, divergent leaf dim structure, and KEPT inner axes that differ in length or
# coordinates (the never-silently-wrong discipline, decisions 16fwcnx / 1iy1r57).
function _pooledstraddle(f, X::TreeRaggedArray, ::Val{want}, threads::Bool, align) where want
    _refusecoords(f, want)          # a pooled bag has no single aligned coordinate vector
    alldims = TreeArrays.dims(X)
    n_outer = ndims(parent(X))
    outer   = ntuple(i -> alldims[i], n_outer)
    all(d -> name(d) in want, outer) || throw(ArgumentError(
        "cannot pool dims " * string(want) * " across a ragged boundary while KEEPING part of this node's " *
        "outer axis " * string(map(name, outer)) * ": keeping one outer axis while pooling another across " *
        "the nesting is not implemented. Reduce every outer axis, or split the tree."))
    isempty(parent(X)) && _emptyreduce(parent(X))
    els   = collect(parent(X))                            # one pass over the outer axis (references, no copy)
    proto = first(els)
    p     = parent(proto)
    p isa AbstractArray || throw(ArgumentError(
        "cannot pool dims " * string(want) * " across a ragged boundary: its leaves are " * string(typeof(proto)) *
        ", not array-backed. Pooling across a record / tuple / doubly-ragged leaf is not implemented -- " *
        "select one field first (`X.field` maps over the leaves), or reduce the inner dim(s) first, then " *
        "the outer axis."))
    keepaxes, keptdims, _, _ = _splitdims(TreeArrays.dims(proto), Val(ndims(p)), Val(want))
    # same structure; kept axes match in length + coords -- or, under `align=`, may differ (realigned below)
    needalign = _assertpoolable(els, proto, keepaxes, keptdims, want, align)
    _checkcoverage((alldims..., dims(proto)...), want)
    _, _, trailing, _ = _splitdims(_pooleddims(els, TreeArrays.dims(proto)), Val(ndims(p)), Val(want))
    ps     = map(parent, els)                             # the leaves' own backing arrays -- never stacked
    ghosts = (trailing..., map(sliced, outer)..., alldims[n_outer+1:end]...)   # reduced inner + outer, sliced
    T      = mapreduce(eltype, promote_type, ps)         # the pooled bag's eltype (what `vcat` would give)
    redaxes = Tuple(i for i in 1:ndims(p) if !(i in keepaxes))
    baglen = sum(P -> _redlen(P, redaxes), ps)           # Σ over leaves; exact at every kept index
    bag    = Vector{T}(undef, baglen)                     # ONE scratch bag per task, refilled IN FULL per kept index
    # `align !== nothing` first: for the default `align = nothing` it folds to `false` at compile time,
    # so the aligned path never widens the default path's return type.
    align !== nothing && needalign && return _alignedstraddle(f, els, ps, keepaxes, keptdims, ghosts, bag, threads, align)
    if isempty(keepaxes)                                  # every inner axis reduced too: one fully-pooled leaf
        _assemble(_leafreduce(f, _fillbag!(bag, map(vec, ps)), threads, align), keptdims, ghosts)
    else                                                  # keep the un-named inner axes; pool per kept index
        sls  = map(Base.Fix2(_eachslice, Val(keepaxes)), ps)
        inds = CartesianIndices(first(sls))
        outs = _tmap(_PoolKernel(f, bag), inds, baglen * length(inds), threads) do pk, i
            pos = _ordinal(inds, i)
            contribs = (vec(_atposition(sl, pos)) for sl in sls)
            _leafreduce(pk.f, _poolinput(pk.f, _fillbag!(pk.bag, contribs)), threads, align)
        end
        _assemble(outs, keptdims, ghosts)
    end
end

# The straddle's kernel state: the kernel plus the pooled bag it is refilled into. The bag is task
# state exactly like a `_ScratchKernel`'s buffer, so a threaded straddle gives every task its own.
struct _PoolKernel{F,T}
    f::F
    bag::Vector{T}
end
_taskcopy(k::_PoolKernel) = _PoolKernel(_taskcopy(k.f), similar(k.bag))
_redlen(P::AbstractArray, redaxes) = prod(ax -> size(P, ax), redaxes; init=1)

# A user kernel may retain its slice in a returned TreeData (or a view of it).
# Only our known scalar/copying reducers can safely see a reusable pooled bag.
_poolinput(f, bag) = copy(bag)
_poolinput(::Union{typeof(mean),typeof(sum),typeof(var),typeof(std),_ScalarKernel,_ScratchKernel}, bag) = bag

# Fill the shared pooled bag from one contribution per leaf -- no per-leaf allocation, one copy per
# element (the old `reduce(vcat, ...)` reallocated per kept index AND copied quadratically across
# leaves). The bag is refilled IN FULL on every call, so a kernel that mutates its slice
# (`quantile!` sorts in place) can never see a previous kept index's tail; a kernel that RETAINS
# its slice receives owned storage through `_poolinput` before the next refill.
function _fillbag!(bag::AbstractVector, contribs)
    n = _refill!(bag, contribs)
    @assert n == length(bag) "_fillbag! under-filled the pooled bag ($n of $(length(bag))): the kept-index slice lengths disagree with the reduced-axis sizes"
    bag
end
# The copy itself, returning how much of the bag it filled: an aligned label pools only the
# leaves that carry it.
function _refill!(bag::AbstractVector, contribs)
    n = 0
    for v in contribs
        copyto!(bag, n + 1, v)
        n += length(v)
    end
    n
end

# Pooling needs positional agreement, not full conformability (todo 1ynv0r4). Every leaf must be
# array-backed at the same rank and carry the same (name, kind) dim STRUCTURE -- a leaf missing a
# named inner dim, or carrying a pre-reduced ghost where the prototype has a live axis (mixed
# provenance: stale parent data pooling beside live data), refuses rather than mis-pool. The KEPT
# inner axes must match in LENGTH and COORDINATES (else one kept index pools positions that mean
# different things); the REDUCED inner axes may differ freely, and so may fixed-dim VALUES
# (`_pooleddims`).
function _assertpoolable(els, proto, keepaxes, keptdims, want, align)
    p1  = parent(proto)
    needalign = false
    ref = _dimlayout(proto)
    for j in 2:length(els)
        el = els[j]
        q  = parent(el)
        q isa AbstractArray || throw(ArgumentError(
            "cannot pool dims " * string(want) * " across a ragged boundary: leaf " * string(j) *
            " is " * string(typeof(el)) * ", not array-backed. Pooling across a record / tuple / " *
            "doubly-ragged leaf is not implemented -- reduce the inner dim(s) first, then the outer axis."))
        sig = _dimlayout(el)
        sig == ref || throw(ArgumentError(
            "cannot pool dims " * string(want) * " across a ragged boundary: leaf " * string(j) *
            " carries dims " * string(map(first, sig)) * " (kinds " * string(map(last, sig)) *
            ") where leaf 1 carries " * string(map(first, ref)) * " (kinds " *
            string(map(last, ref)) * "). Pooling needs every leaf to carry the same dim structure " *
            "-- reduce the divergent leaves to a common shape first, or split the tree."))
        ndims(q) == ndims(p1) || throw(ArgumentError(
            "cannot pool dims " * string(want) * " across a ragged boundary: leaf " * string(j) *
            " has a rank-" * string(ndims(q)) * " parent where leaf 1 has rank-" *
            string(ndims(p1)) * ". Pooling needs every leaf at the same rank."))
        for (ax, kd) in zip(keepaxes, keptdims)
            n1, nj = size(p1, ax), size(q, ax)
            agree = n1 == nj && _poolcoordsagree(meta(TreeArrays.dims(el)[ax]).values, meta(kd).values)
            agree && continue
            align === nothing || (needalign = true; continue)   # realigned by label in `_alignedstraddle`
            n1 == nj || throw(ArgumentError(
                "cannot pool dims " * string(want) * " across a ragged boundary: the KEPT inner axis " *
                "`:$(name(kd))` is not conformable across leaves -- lengths differ (leaf 1: $n1, leaf " *
                "$j: $nj). Only REDUCED axes may differ in length across pooled leaves: name " *
                "`:$(name(kd))` in `dims=` too, " * _ALIGNHINT * ", or split the tree."))
            throw(ArgumentError(
                "cannot pool dims " * string(want) * " across a ragged boundary: the KEPT inner axis " *
                "`:$(name(kd))` is not conformable across leaves -- leaf $j carries different " *
                "coordinates than leaf 1 (an unlabelled axis and a labelled one also differ). " *
                "Pooling needs every kept axis to mean the same positions in every leaf: " *
                _ALIGNHINT * "."))
        end
    end
    needalign
end

# ===================== `align=` -- pooling leaves whose KEPT axis differs (decision 1ibupji) =====================
# A reduction that pools a ragged outer axis (participants) while KEEPING an inner axis (time) needs
# every leaf to mean the same thing at kept position k. When the leaves' kept axis differs (each
# participant has its own number of trials), there is no single right answer to "the band at t" --
# the participants present change along t -- so the default refuses by name and the caller says how
# to handle it (user, on 1ibupji: "we need a kwarg that specifies how to handle this"):
#   :union      every label any leaf carries; at each, pool the leaves that carry it
#   :intersect  only the labels every leaf carries
# Labels are matched by VALUE (`isequal`), never by position, so an unlabelled axis that would need
# aligning refuses. Output order: the sorted union when every leaf's labels are ascending numbers
# (trial indices, times), else the order first met, leaf by leaf. Cost: one hash pass over the
# labels plus a sort -- n log n in the label count -- then the same streaming pool as before.
_checkalign(::Nothing) = nothing
_checkalign(a::Symbol) = a === :union || a === :intersect ? nothing : _badalign(a)
_checkalign(a) = _badalign(a)
_badalign(a) = throw(ArgumentError("align=" * repr(a) * " is not an alignment policy: " * _ALIGNHINT *
    ", or leave `align` unset to refuse leaves whose kept axes differ."))

# One kept axis -> (output dim, per-leaf output => local positions or `nothing`, output length).
# `nothing` = every leaf already agrees (same length + labels): the identity, leaf 1's dim kept as is.
function _alignaxis(ds, ns, align::Symbol)
    d1 = first(ds)
    nm = name(d1)
    all(==(first(ns)), ns) && all(d -> _poolcoordsagree(meta(d).values, meta(d1).values), ds) &&
        return (d1, nothing, first(ns))
    for (j, (d, n)) in enumerate(zip(ds, ns))
        meta(d).values === missing && throw(ArgumentError(
            "cannot align the `:" * string(nm) * "` axis across leaves (align=:" * string(align) * "): leaf " *
            string(j) * "'s `:" * string(nm) * "` is unlabelled, and `align` matches positions by their LABELS, " *
            "never by position. Give the axis coordinates, e.g. `:" * string(nm) * " => 1:n`."))
        length(d) == n || throw(DimensionMismatch(
            "cannot align leaf $j's `:$nm` axis of length $n with $(length(d)) labels."))
    end
    labels, maps = _alignlabels(map(coords, ds), align, nm)
    (TreeDim(nm, labels), maps, length(labels))
end

function _alignlabels(ls::AbstractArray, align::Symbol, nm::Symbol)
    # A common supertype keeps each original key. Numeric promotion (e.g. by vcat)
    # can round a distinct integer to an existing Float32 label before matching.
    T = mapreduce(eltype, typejoin, ls)
    out = T[]
    counts = Dict{T,Int}()
    for (j, l) in enumerate(ls)
        allunique(l) || throw(ArgumentError(
            "cannot align the `:" * string(nm) * "` axis across leaves (align=:" * string(align) * "): leaf " *
            string(j) * " repeats a `:" * string(nm) * "` label, so a label does not name one position. " *
            "Make the labels unique."))
        for x in l
            n = get(counts, x, 0)
            n == 0 && push!(out, x)
            counts[x] = n + 1
        end
    end
    align === :intersect && filter!(x -> counts[x] == length(ls), out)
    isempty(out) && throw(ArgumentError(
        "cannot align the `:" * string(nm) * "` axis across leaves with align=:intersect: the leaves share " *
        "no `:" * string(nm) * "` label. Use `align = :union`, or split the tree."))
    all(l -> all(x -> x isa Real, l) && issorted(l), ls) && sort!(out)
    positions = Dict{T,Int}(x => i for (i, x) in enumerate(out))
    maps = map(ls) do l
        [positions[x] => i for (i, x) in enumerate(l) if haskey(positions, x)]
    end
    out, maps
end

# Only a newly aligned axis gets a new index range. Match all leaves by
# position, including those whose backing starts at a different index.
_alignedindices(plan, refaxes) = CartesianIndices(map(plan, refaxes) do (_, positions, n), ax
    isnothing(positions) ? ax : Base.OneTo(n)
end)
_ordinal(inds, i) = i - first(inds) + oneunit(i)

# Invert only label combinations actually present in each leaf, in leaf order.
# Shared axes (often all draws and chains) take a single slot: output key 1,
# local position 0 meaning "pass through the requested position".
function _contributors(plan::NTuple{N,Any}, nleaves, align) where N
    maps = map(x -> x[2], plan)
    varying = map(!isnothing, maps)
    entries = Dict{CartesianIndex{N},Vector{Pair{Int,CartesianIndex{N}}}}()
    for j in 1:nleaves
        axes = map(m -> isnothing(m) ? (1 => 0,) : m[j], maps)
        for positions in Iterators.product(axes...)
            key = CartesianIndex(map(first, positions))
            loc = CartesianIndex(map(last, positions))
            push!(get!(valtype(entries), entries, key), j => loc)
        end
    end
    # Detect holes before allocating a potentially huge rectangular union.
    # At most length(entries) + 1 lookups are needed to find the first hole.
    if align === :union && count(varying) > 1
        for key in CartesianIndices(map((v, p) -> v ? p[3] : 1, varying, plan))
            haskey(entries, key) || _noleafat(map(first, plan), key, align)
        end
    end
    (; varying, entries)
end
_atlabel(index, I) = index.entries[CartesianIndex(map((v, i) -> v ? i : 1, index.varying, Tuple(I)))]
_localidx(loc, I) = CartesianIndex(map((p, i) -> iszero(p) ? i : p, Tuple(loc), Tuple(I)))

# Reachable only when SEVERAL kept axes are aligned under :union: each axis's union is fine, but a
# combination of labels may be carried by no leaf at all. There is no slice to reduce there.
_noleafat(dims, I, align) = throw(ArgumentError(
    "cannot align with align=:" * string(align) * ": no leaf carries the label combination " *
    string(map((d, i) -> name(d) => _labelat(meta(d).values, i), dims, Tuple(I))) * " of the aligned axes " *
    string(map(name, dims)) * ". Use `align = :intersect`, or align one axis at a time."))
_labelat(::Missing, i) = i
_labelat(labels, i) = _atposition(labels, i)

# The pooled straddle with realigned kept axes: per output label (combination), refill the bag from
# the leaves that carry it -- the same streaming pool, just over a per-label subset of leaves.
function _alignedstraddle(f, els, ps, keepaxes, keptdims, ghosts, bag, threads::Bool, align::Symbol)
    plan = map(keepaxes) do ax
        _alignaxis(map(el -> TreeArrays.dims(el)[ax], els), map(P -> size(P, ax), ps), align)
    end
    contributors = _contributors(plan, length(els), align)
    sls  = map(Base.Fix2(_eachslice, Val(keepaxes)), ps)
    inds = _alignedindices(plan, axes(first(sls)))
    outs = _tmap(_PoolKernel(f, bag), inds, sum(length, ps), threads) do pk, i
        I = _ordinal(inds, i)
        n = _refill!(pk.bag, (vec(_atposition(sls[j], _localidx(loc, I))) for (j, loc) in _atlabel(contributors, I)))
        _leafreduce(pk.f, _poolinput(pk.f, view(pk.bag, 1:n)), threads, align)
    end
    _assemble(outs, map(first, plan), ghosts)
end

# Kept-axis coordinates agree under the codebase's `_sigmatch` notion (the `===` fast path plus an
# `isequal` fallback -- missing-safe, NaN-safe), with a content fallback so the same labels in
# different containers (a Tuple beside a Vector) still pool instead of falsely refusing.
_poolcoordsagree(a, b) = _sigmatch(a, b) || _poolcoordsagree_content(a, b)
_poolcoordsagree_content(a::Union{Tuple,AbstractArray,AbstractRange}, b::Union{Tuple,AbstractArray,AbstractRange}) =
    length(a) == length(b) && all(((x, y),) -> isequal(x, y), zip(a, b))
_poolcoordsagree_content(a, b) = false

# wrap `outs` (the raw per-slice kernel outputs -- already TreeData/record/scalar pieces,
# never stacked/pivoted) as one TreeData over the kept + reduced-as-ghost dims.
# When ALL of a node's axes were reduced (`keepaxes` empty), `outs` is a SINGLE child TreeData,
# not an array. Wrapping it in a fresh TreeData would build a `TreeData{<:TreeData}` node with no
# use -- an artifact a chained reduction (reduce :subject THEN :draw) then chokes on (`_eltype`
# and `mapslices` have no method for it). Instead MERGE the reduced-as-ghost
# dims straight into the child via the appending constructor (`TreeData(::TreeData, dims...)`,
# types.jl), so the ghosts trail the child's own axes and no wrapper level is created. `keptdims`
# is empty in this branch by construction (a single child <=> `keepaxes` empty), so only
# `trailing` carries dims to merge.
# A kernel that returns a plain NamedTuple per slice would gather into an array of structs:
# the shape 0.2.0 refuses at construction (decision 1c2lsko), because it matches none of the
# four leaf aliases and fails late inside the next reduction (`convert(NamedTuple -> Float64)`).
# Refuse it here too, at the points the gathered results are wrapped, and say what to return.
# Dispatch on the gathered type, so every other path pays nothing.
_refuserecords(vals) = vals
_refuserecords(vals::Union{NamedTuple, AbstractArray{<:NamedTuple}}) = error(
    "TreeArrays: the kernel returned a plain NamedTuple per slice (" *
    string(vals isa NamedTuple ? typeof(vals) : eltype(vals)) * "), which would gather into an " *
    "array of structs -- a shape no reduction can read. Return a named record leaf instead, " *
    "`TreeData(:stat => (; lo = …, hi = …))` (as `quantile(X, p::NamedTuple)` does with `:quantile`), " *
    "or a scalar.")
_assemble(outs, keptdims, trailing)           = _gathered(outs, (;dims = (keptdims..., trailing...)))
_assemble(outs::TreeData, keptdims, trailing) = TreeData(outs, keptdims..., trailing...)
