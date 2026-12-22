# ===================== Tables.jl integration =====================
# A reduced TreeData is a lazy Tables.jl COLUMN source: nothing melts/
# densifies at construction (eager compute / lazy assembly, decision
# 1uzarfr) -- every column handed back by `Tables.columns` is a lazy VIEW
# computed on access (decision from the user's live steering, 2026-07-06:
# TA->AoV must never repeat metadata before the final JSON-values boundary).
# `Tables.columnnames`/`Tables.schema` are computed from the TYPE alone (no
# instance access at all) wherever the type can answer; below an array/tuple-
# of-TreeData boundary whose element type is not concrete they read each
# sibling's storage-free LAYOUT instead (`_meltschema`, snag
# treedata-abstrac-14b2e828).
#
# RAGGED trees melt LONG (snag `ragged-tree-cann`). Long form needs no
# rectangularity -- each row's coordinate is read from the position it
# occupies in its OWN sub-tree -- so an outer array/tuple-of-TreeData axis
# whose siblings have different row counts, different axis coordinates, or
# different fixed-dim values is a first-class source here. Row count is
# `sum(length, leaves)` rather than a product of axis extents; `_plan`
# expresses that with a CSR offset table (`RaggedPlan`). A dim whose values
# differ between siblings, ragged or not, is re-read per row from the sibling
# the row lands in (`WalkAxisColumn`/`WalkConstColumn`). `Tables.schema` is
# unchanged and still type-only: the column names and types of a ragged
# melt are exactly its rectangular counterpart's, which is why it already
# reported them correctly while `Tables.columns` refused.
#
# A NON-CONCRETE tree type melts too: siblings whose TYPES differ only in
# storage -- a `TreeData[]` filled in a loop, a `view` coordinate beside a
# `Vector` one, a `:dose_mg` axis of `(10, 20)` beside one of `(20,)`, a
# `Matrix` backing beside a `view` -- share one storage-free layout, and
# `_meltschema` serves that layout's schema (see `_walkable`/`_canon`).
# Siblings that differ in dim names, kinds, element types or nesting are
# refused by name there; an EMPTY abstract container (`TreeData(TreeData[],
# …)`) has no element to read a layout from and is refused by name too.
#
# One shape remains unsupported, because it is genuinely not expressible
# rather than merely unbuilt:
#   * `TreeTable(x; wide=…)` over a ragged tree. A pivot spreads one axis's
#     levels into columns, which needs ONE level set and ONE column length;
#     a ragged axis has neither. Caught in `_pivotcolumns`, and it says so.
# RECORD FIELDS are also still required to share one row shape -- they lay
# out side by side over ONE shared row space by construction (wide emit,
# decision 1kpyu7n), so a differing-shape field is not a raggedness this
# melt can express either.
#
# Supported shape (errors clearly otherwise -- never a silently-wrong table):
# recurses over the SAME structural cases `_schema` already dispatches on:
# TreeRaggedArray (outer array of TreeData -- recurse through ONE
# representative element; `_agreeing` decides per dim whether it may speak for
# every sibling), TreeArray / TreeTuple
# (array/tuple-backed leaf -- one row per position, `:value` column), and a
# generic `TreeData` fallback (a bookkeeping wrapper around another
# TreeData, or a bare scalar leaf).
#
# TreeNamedTuple (record) is WIDE, not long (decision 1kpyu7n, user-directed
# 2026-07-06 -- "why pivot to long at all?" for an inherently wide-sliceable
# rectangular reduction): each field becomes its OWN column-group,
# name-prefixed (nesting composes: `outer_inner_...`), sharing the SAME row
# index as its siblings -- the record itself contributes NO row-dim (no
# field-key column, unlike the earlier long-mode design this replaces).
# Fields may have heterogeneous TYPES (decision 1vbt15w) -- each gets its
# own concretely-typed `ValueColumn`, never a shared/boxed one -- but MUST
# share identical deeper row-shape (sizes, coordinate values, AND dim
# name/kind -- `_checkfieldcoords`) since they lay out side by side over
# one shared row space; a scalar field beside an axis-bearing field
# (differing row-shape entirely) is an explicit non-goal, not attempted.
#
# Ghost/missing/fixed dim -> column mapping (decision oni1bc):
#   `sliced` ghost (values === nothing)   -> dropped, no coordinate to record
#   unlabelled axis (values === missing)  -> column kept, value = 1-based position
#   fixed scalar (e.g. quantile's scalar p, or a fixed `random_effect=:on` dim)
#                                          -> column kept, constant every row
#   (a stray real axis with no enclosing array/tuple/record position is
#   unsupported -- there's nowhere to read a per-row coordinate from)

using Tables

_dimvalue(d::TreeDim, i::Int) = _dimvalue(meta(d).values, i)
_dimvalue(::Missing, i::Int) = i
_dimvalue(v::Union{Tuple,AbstractArray,AbstractRange}, i::Int) = _atposition(v, i)

_fixedtype(::Type{T}) where {N,M,T<:TreeDim{N,M}} = fieldtype(M, :values)

_axistype(::Type{T}) where {N,M,T<:TreeDim{N,M}} = _axisvaltype(fieldtype(M, :values))
_axisvaltype(::Type{Missing}) = Int
_axisvaltype(V::Type{<:Union{Tuple,AbstractArray,AbstractRange}}) = eltype(V)

# AbstractArray uses ndims (mirrors `_reduceouter`'s array handling); Tuple
# (a TreeTuple leaf) is a plain 1-dimensional positional sequence.
_nax(::Type{<:AbstractArray{<:Any,N}}) where N = N
_nax(::Type{<:Tuple}) = 1

# a dims tuple (of TreeDim instances OR types -- `_dimkind` works on both)
# with NO positional axis of its own: every entry must be ghost (dropped) or
# fixed (kept); a real axis here has no per-row position to read from.
function _flatfixed(alldims)
    any(d -> _dimkind(d) === :axis, alldims) &&
        error("TreeArrays Tables adapter: a real axis dim among $(map(name, alldims)) has no enclosing array/tuple/record position -- unsupported shape")
    filter(d -> _dimkind(d) === :fixed, alldims)
end

# split a node's own `dims(X)` tuple into (leading real per-position axes,
# trailing fixed dims [ghosts dropped]) at the parent-array-axis boundary --
# mirrors `_reduceouter`'s positional-axis invariant.
function _splitmelt(alldims::Tuple, nax::Int)
    axdims, rest = alldims[1:nax], alldims[nax+1:end]
    all(d -> _dimkind(d) === :axis, axdims) ||
        error("TreeArrays Tables adapter: expected the first $nax dims to be real array axes (positionally), got $(map(name, axdims)) with kinds $(map(_dimkind, axdims))")
    axdims, _flatfixed(rest)
end

# ---- schema: (names, types) from the TYPE alone, no instance access. ----
# There are two flavours of raggedness, and only one of them is an instance property.
# Siblings that differ only in SIZE (`randn(2)` beside `randn(3)`, both `:time`) share a
# type, so the type-level walk below succeeds and `_plan` melts them long on the instance.
# But siblings that differ in axis LENGTH-AS-TYPE -- a `:dose_mg` axis of `(10, 20)` beside
# one of `(20,)` -- have different `TreeDim` types, so `[a, b]` widens to a non-concrete
# eltype that this walk cannot see through. The melt entry points route such a tree
# through `_meltschema`, which hands this walk the siblings' agreed concrete LAYOUT
# (`_canon`, below) instead of the non-concrete type.
function _schema(::Type{T}) where T<:TreeData
    # A non-concrete `T` has no static schema to walk. The melt entry points never
    # hand one over -- `_meltschema` reads a non-concrete boundary's siblings by
    # instance and walks their agreed, concrete layout instead -- so reaching this
    # means a caller asked a bare TYPE. Name it, rather than letting the accessors
    # below die with Base's "type NamedTuple has no field dims".
    isconcretetype(T) || error("TreeArrays Tables adapter: `$T` is not a concrete TreeData type, so no schema can be walked from the type alone -- ask the instance (`Tables.schema(x)`), which reads each sibling's layout; an empty container must carry its element type (`TreeData(typeof(leafproto)[], :assay_name => String[])`, not `TreeData(TreeData[], ...)`)")
    P = fieldtype(T, :parent)
    alldims = _alldimsof(T)
    names, types = _ownschema(T, P, alldims)
    cnames, ctypes = _childschema(T, P)
    (Tuple(vcat(names, collect(cnames))), Tuple(vcat(types, collect(ctypes))))
end

function _ownschema(::Type{T}, ::Type{P}, alldims) where {T<:TreeData,P<:Union{AbstractArray,Tuple}}
    axdims, fixed = _splitmelt(alldims, _nax(P))
    (Symbol[map(name, axdims)..., map(name, fixed)...],
     Type[map(_axistype, axdims)..., map(_fixedtype, fixed)...])
end
function _ownschema(::Type{T}, ::Type{P}, alldims) where {T<:TreeData,P<:NamedTuple}
    recname = name(fieldtype(fieldtype(T, :meta), :outer_dim))
    own = filter(d -> name(d) !== recname, alldims)
    _verifycontaineraxes(own, P)   # parroted live axes name-match the rep field (values are instance-only)
    shared = _sharedfixednames(P)
    fixed = _flatfixed(filter(d -> _dimkind(d) !== :axis && !(name(d) in shared), own))
    (Symbol[map(name, fixed)...], Type[map(_fixedtype, fixed)...])
end

# A record container may parrot its fields' live axes in its own dims: a reduction adopts the
# sample field's dims onto the container (`_mapslices(::TreeNamedTuple)`), and a hand-built
# record may declare its fields' axes explicitly (todo 1m5087w). Those duplicate the fields'
# own axes, so they contribute NO columns -- but they are VERIFIED, never ignored: every live
# container axis must name-match a live axis of the representative field here (values are
# instance-only, so `Tables.schema` -- like the rowdims-mismatch shape -- succeeds and
# `Tables.columns` is where a value divergence is caught), and `_verifycontaineraxis` checks
# the values there. A container axis with no field counterpart, or with divergent labels,
# throws BY NAME. A parroted fixed dim (a `dose` every field carries) contributes no column
# either (`_sharedfixednames`); any other fixed dim is the container's own and gets one.
function _verifycontaineraxes(own, ::Type{P}) where P<:NamedTuple
    any(d -> _dimkind(d) === :axis, own) || return nothing
    fnames = _repfieldaxisnames(P)
    for d in own
        _dimkind(d) === :axis || continue
        name(d) in fnames || error("TreeArrays Tables adapter: container axis `:$(name(d))` " *
            "has no counterpart axis in this record's fields -- a record container's live axes must " *
            "duplicate its fields' axes (as a reduction leaves them), not declare new ones")
    end
    nothing
end
function _repfieldaxisnames(::Type{P}) where P<:NamedTuple
    fieldcount(P) == 0 && return ()
    F = fieldtype(P, 1)
    F <: TreeData || return ()
    fall = _alldimsof(F)
    Tuple(name(d) for d in fall if _dimkind(d) === :axis)
end
# The fixed dims a record's fields emit as ONE unprefixed column: the representative's, where
# `_wideschema` shares its dims. Fields that fan out prefix theirs (`a_dose`), so they share none.
function _sharedfixednames(::Type{P}) where P<:NamedTuple
    fieldcount(P) > 0 && all(F -> F <: TreeData, fieldtypes(P)) || return ()
    F = fieldtype(P, 1)
    Q = _parentof(F)
    Q <: NamedTuple && return ()
    Q <: TreeData && return _sharedfixednames(NamedTuple{fieldnames(P),Tuple{map(_parentof, fieldtypes(P))...}})
    Tuple(name(d) for d in _alldimsof(F) if _dimkind(d) === :fixed)
end
function _verifycontainerfixed(d::TreeDim, rep::TreeData)
    parent(rep) isa TreeData && return _verifycontainerfixed(d, parent(rep))
    ds = TreeArrays.dims(rep)
    v = meta(ds[findfirst(x -> name(x) === name(d), ds)]).values
    isequal(v, meta(d).values) || error("TreeArrays Tables adapter: container dim `:$(name(d))` is " *
        "$(repr(meta(d).values)), but the record's fields carry $(repr(v)) -- a record container must " *
        "duplicate its fields' value, not diverge")
    nothing
end
function _verifycontaineraxis(d::TreeDim, rep)
    n = name(d)
    rep isa TreeData || error("TreeArrays Tables adapter: container axis `:$n` has no counterpart " *
        "axis in this record's fields -- the fields are not TreeData")
    fd = findfirst(x -> name(x) === n && _dimkind(x) === :axis, TreeArrays.dims(rep))
    isnothing(fd) && error("TreeArrays Tables adapter: container axis `:$n` has no counterpart " *
        "axis in this record's fields -- a record container's live axes must duplicate its " *
        "fields' axes (as a reduction leaves them), not declare new ones")
    _poolcoordsagree(meta(TreeArrays.dims(rep)[fd]).values, meta(d).values) || error(
        "TreeArrays Tables adapter: container axis `:$n` carries different coordinates than the " *
        "record fields' `:$n` axis -- the container must duplicate its fields' labels, not diverge")
    nothing
end
function _ownschema(::Type{T}, ::Type{P}, alldims) where {T<:TreeData,P}   # bookkeeping wrapper (P<:TreeData) or scalar leaf
    fixed = _flatfixed(alldims)
    (Symbol[map(name, fixed)...], Type[map(_fixedtype, fixed)...])
end

# Chained reductions can store children in tuples or arrays. Schema and
# column construction must descend through both kinds of storage alike.
const _TreeSeq = Union{AbstractArray{<:TreeData},Tuple{Vararg{TreeData}}}
_childschema(::Type{T}, ::Type{P}) where {T<:TreeData,P<:_TreeSeq} = _schema(eltype(P))
_childschema(::Type{T}, ::Type{P}) where {T<:TreeData,P<:Union{AbstractArray,Tuple}} = ((:value,), (eltype(P),))
_childschema(::Type{T}, ::Type{P}) where {T<:TreeData,P<:NamedTuple} = _wideschema(P)
_childschema(::Type{T}, ::Type{P}) where {T<:TreeData,P<:TreeData} = _schema(P)   # bookkeeping wrapper -> recurse straight through
function _childschema(::Type{T}, ::Type{P}) where {T<:TreeData,P}   # scalar leaf
    P === Missing && error("TreeArrays Tables adapter: an absent-dim `missing` sentinel is not representable as a table row -- unsupported shape")
    ((:value,), (P,))
end

_fieldschema(::Type{F}) where F<:TreeData = _schema(F)
function _fieldschema(::Type{F}) where F
    F === Missing && error("TreeArrays Tables adapter: a record field holding the absent-dim `missing` sentinel is not representable as a table row -- unsupported shape")
    F <: AbstractArray && error("TreeArrays Tables adapter: a raw (non-TreeData) array-valued record field carries no dim labels -- unsupported shape")
    ((:value,), (F,))
end

# wide-emit column naming (decision 1kpyu7n): a field's terminal `:value`
# becomes just the field's own name; a field that itself melts to MULTIPLE
# sub-columns (a nested record, or a multi-valued leaf) prefixes each with
# the field name -- so nesting composes into `outer_inner` naturally, with
# no bound on depth. No uniformity requirement across fields anymore
# (dropped, along with it, the old "heterogeneous records unsupported"
# restriction -- that existed only because LONG mode funneled every field
# into ONE shared `:value` column, which needed one shared type; wide mode
# gives every field its own column, so nothing requires it -- user decision
# 1vbt15w, relax).
_prefixname(fname::Symbol, sub::Symbol) = sub === :value ? fname : Symbol(fname, :_, sub)

_parentof(::Type{T}) where T<:TreeData = fieldtype(T, :parent)

# ---- melt LAYOUT: the instance fallback for a tree whose TYPE cannot answer
#      (snag treedata-abstrac-14b2e828). ----
# `_schema` walks the TYPE, so it stops at the first array/tuple-of-TreeData
# boundary whose element type is not concrete. Siblings land there for reasons
# that do not change a single column: a `TreeData[]` filled in a loop (one
# concrete child type behind an abstract eltype), coordinates handed over in
# different CONTAINERS (`Vector` / `view` / range / a tuple of another length),
# or backings that differ the same way (`Matrix` beside a `view`). Every
# reduction accepts those trees; refusing to melt them made consumers narrow
# vectors and copy coordinates by hand before every melt.
#
# A melt reads exactly this much of a type: dim names and kinds, coordinate and
# backing ELEMENT types, record fields and nesting. `_canontype` keeps all of
# that and replaces only the containers (`Vector{eltype}` coordinates,
# `Array{eltype,N}` backings), so two siblings melt alike iff their canonical
# types are EQUAL, and `_schema` of that type is their shared schema. Where the
# type still answers (`_walkable`), nothing changes: `_meltschema` takes the
# type-only `_schema` path untouched. Only below a boundary it cannot see
# through does `_canon` read the instance -- one `typeof` per sibling, one
# canonical type per distinct sibling type; O(structure), never O(rows).
#
# Agreement is EXACT, never promoted: an `Int` coordinate beside a `Float64`
# one, a missing axis or a different nesting refuses by name -- a melt that
# coerced one sibling into another's column type would hand back a
# valid-looking table the data does not support. Equal canonical types are
# also what the column builder relies on: it reads every sibling through ONE
# representative's dim positions (`WalkAxisColumn`'s `S`/`D`), which is sound
# only when every sibling nests the same way.
_walkable(::Type{T}) where T<:TreeData = isconcretetype(T) && _walkable(_parentof(T))
_walkable(::Type{P}) where P<:AbstractArray{<:TreeData} = _walkable(eltype(P))
_walkable(::Type{P}) where P<:Tuple{TreeData,Vararg{TreeData}} = _walkable(eltype(P))   # "at least one" -- see `_eltype` (types.jl)
_walkable(::Type{P}) where P<:NamedTuple = all(_walkable, fieldtypes(P))
_walkable(::Type) = true   # plain array / tuple / scalar leaf

_canontype(::Type{T}) where T<:TreeData = TreeData{_canonparent(_parentof(T)), _canonmeta(fieldtype(T, :meta))}
_canonparent(::Type{P}) where P<:AbstractArray{<:TreeData} = Array{_canontype(eltype(P)), ndims(P)}
_canonparent(::Type{P}) where P<:Tuple{TreeData,Vararg{TreeData}} = Vector{_canontype(eltype(P))}
_canonparent(::Type{P}) where P<:AbstractArray = Array{eltype(P), ndims(P)}
_canonparent(::Type{Tuple{}}) = Tuple{}   # keeps today's zero-field behaviour exactly
_canonparent(::Type{P}) where P<:Tuple = Vector{eltype(P)}
_canonparent(::Type{P}) where P<:NamedTuple = NamedTuple{fieldnames(P), Tuple{map(_canonfield, fieldtypes(P))...}}
_canonparent(::Type{P}) where P<:TreeData = _canontype(P)   # bookkeeping wrapper
_canonparent(::Type{P}) where P = P                          # scalar leaf terminal
_canonfield(::Type{F}) where F<:TreeData = _canontype(F)
_canonfield(::Type{F}) where F = F

_canonmeta(::Type{M}) where M<:NamedTuple = NamedTuple{fieldnames(M), Tuple{map(_canonmetafield, fieldtypes(M))...}}
_canonmetafield(::Type{D}) where D<:TreeDim = _canondim(D)
_canonmetafield(::Type{D}) where D<:Tuple{Vararg{TreeDim}} = Tuple{map(_canondim, fieldtypes(D))...}
_canonmetafield(::Type{X}) where X = X
_canondim(::Type{TreeDim{N,M}}) where {N,M} =
    TreeDim{N, NamedTuple{fieldnames(M), Tuple{map((k, V) -> k === :values ? _canoncoords(V) : V, fieldnames(M), fieldtypes(M))...}}}
_canoncoords(::Type{V}) where V<:Union{Tuple,AbstractArray,AbstractRange} = Vector{eltype(V)}
_canoncoords(::Type{V}) where V = V   # `missing` (unlabelled), `nothing` (ghost) or a fixed scalar

# The instance walk, entered only where `_walkable` says the type cannot answer.
_canon(X::TreeData) = _walkable(typeof(X)) ? _canontype(typeof(X)) :
    TreeData{_canonnode(parent(X), X), _canonmeta(typeof(meta(X)))}
_canonnode(p::AbstractArray{<:TreeData}, X) = Array{_canonelems(p, X), ndims(p)}
_canonnode(p::Tuple{TreeData,Vararg{TreeData}}, X) = Vector{_canonelems(p, X)}
_canonnode(p::NamedTuple, X) = NamedTuple{keys(p), Tuple{map(_canonfieldof, values(p))...}}
_canonnode(p::TreeData, X) = _canon(p)
_canonnode(p, X) = _canonparent(typeof(p))
_canonfieldof(v::TreeData) = _canon(v)
_canonfieldof(v) = _canonfield(typeof(v))

# The siblings of one array/tuple-of-TreeData boundary: their common canonical
# type, or a named refusal. A walkable sibling TYPE canonicalizes the same way for
# every instance, so each distinct one is computed once (`seen`); a non-walkable
# sibling is read instance by instance, because what it holds below can differ.
function _canonelems(p, X)
    E = eltype(p)
    _walkable(E) && return _canontype(E)
    isempty(p) && error("TreeArrays Tables adapter: `$E` is not a concrete TreeData type and this container is EMPTY, so there is no element to read its layout from -- an empty container must carry its element type (`TreeData(typeof(leafproto)[], :assay_name => String[])`, not `TreeData(TreeData[], ...)`)")
    rep = first(p)
    C = _canon(rep)
    seen = _walkable(typeof(rep)) ? Any[typeof(rep)] : Any[]
    for (k, x) in enumerate(p)
        k == 1 && continue
        T = typeof(x)
        any(S -> S === T, seen) && continue
        Ck = _canon(x)
        Ck == C || _layouterror(X, k, C, Ck)
        _walkable(T) && push!(seen, T)
    end
    C
end

function _layouterror(X, k, C, Ck)
    axes = map(name, filter(d -> _dimkind(d) === :axis, TreeArrays.dims(X)))
    (n1, t1), (nk, tk) = _schema(C), _schema(Ck)
    what = (n1, t1) == (nk, tk) ? "elements 1 and $k melt to the same columns $n1 but nest their dims differently" :
                                  "element 1 melts to $n1 :: $t1, element $k to $nk :: $tk"
    error("TreeArrays Tables adapter: the sub-trees along $axes do not melt to one table -- " *
          "$what. A long melt lays every sibling's rows under ONE set of columns, so siblings may differ in " *
          "storage (coordinate or backing containers: `Vector` / `view` / range / tuple, `Matrix` / `view`) " *
          "and in shape, but not in dim names, dim kinds, element types or nesting.")
end

# The schema a melt serves: type-only wherever the type can answer (unchanged), the
# instance's agreed layout below a boundary it cannot see through.
_meltschema(X::TreeData) = _walkable(typeof(X)) ? _schema(typeof(X)) : _schema(_canon(X))

# ---- TYPE-level mirror of `_buildwide` (see its comment for the full
#      rationale) -- same de-duplication (shared axis/fixed columns from a
#      representative field's TYPE; fan out only at a terminal value or a
#      nested record), so `Tables.schema` (type-only) and `Tables.columns`
#      (instance-based) always report the IDENTICAL column set. `ftypes` is
#      a NamedTuple whose VALUES are field TYPES (`Type` objects, not
#      instances) -- the type-level analogue of `_buildwide`'s runtime
#      `fields::NamedTuple` of current-node values.
#      Assumes, as `_buildwide` does (backed by `_plan`'s
#      RUNTIME checks), that fields share the same STRUCTURAL kind at each
#      shared level -- a same-size-but-different-container-kind mismatch
#      (e.g. one field Tuple-backed, another Array-backed, coincidentally
#      both length 3) isn't distinguishable from TYPES alone; this is an
#      accepted non-goal, the same footing as the existing
#      regular/rectangular-only ragged scope.
function _wideschema(::Type{P}) where P<:NamedTuple
    ftypes = NamedTuple{fieldnames(P)}(fieldtypes(P))
    _wideschema_dispatch(first(values(ftypes)), ftypes)
end

function _wideschema_dispatch(::Type{F}, ftypes) where F<:TreeData
    # a field NOT even TreeData-wrapped here (a raw array, `missing`, or any
    # other divergent shape) can't safely share the representative's axis
    # walk -- bypass sharing for the WHOLE record and let `_schemafanout`
    # process every field independently via `_fieldschema`, which raises
    # the correct explicit errors (raw array / absent-dim `missing`) instead
    # of a confusing internal MethodError from blindly unwrapping a
    # non-TreeData type.
    all(FT -> FT <: TreeData, values(ftypes)) || return _schemafanout(ftypes)
    _wideschema_parent(_parentof(F), F, ftypes)
end
_wideschema_dispatch(::Type{F}, ftypes) where F = _schemafanout(ftypes)   # rep is a plain (non-TreeData) field type -- every field independently a terminal NOW

function _wideschema_parent(::Type{Prep}, ::Type{F}, ftypes) where {Prep<:Union{AbstractArray,Tuple},F<:TreeData}
    axdims, fixed = _splitmelt(_alldimsof(F), _nax(Prep))
    cnames, ctypes = _wideschemachild(Prep, ftypes)
    (Tuple(vcat(collect(map(name, axdims)), collect(map(name, fixed)), collect(cnames))),
     Tuple(vcat(collect(map(_axistype, axdims)), collect(map(_fixedtype, fixed)), collect(ctypes))))
end
_wideschema_parent(::Type{Prep}, ::Type{F}, ftypes) where {Prep<:TreeData,F<:TreeData} =   # bookkeeping wrapper -- peel through per field, keep sharing
    _wideschema_dispatch(Prep, NamedTuple{keys(ftypes)}(map(_parentof, values(ftypes))))
_wideschema_parent(::Type{Prep}, ::Type{F}, ftypes) where {Prep<:NamedTuple,F<:TreeData} =   # nested record -- fields may diverge in TYPE here (heterogeneity allowed), fan out fully
    _schemafanout(ftypes)
function _wideschema_parent(::Type{Prep}, ::Type{F}, ftypes) where {Prep,F<:TreeData}   # a scalar terminal held by a (possibly fixed-dim-bearing) TreeData
    fixed = _flatfixed(_alldimsof(F))
    vnames, vtypes = _schematerminalfanout(ftypes, FT -> _parentof(FT))
    (Tuple(vcat(collect(map(name, fixed)), collect(vnames))), Tuple(vcat(collect(map(_fixedtype, fixed)), collect(vtypes))))
end

_wideschemachild(::Type{P}, ftypes) where P<:_TreeSeq =
    _wideschema_dispatch(eltype(P), _fieldelements(ftypes))
_wideschemachild(::Type{P}, ftypes) where P<:Union{AbstractArray,Tuple} =
    _wideschemaleaf(_fieldelements(ftypes))
_fieldelements(ftypes) = map(FT -> eltype(_parentof(FT)), ftypes)

# The REPRESENTATIVE (first) field's elements are plain values here, but another field's
# may be TreeData: a record-valued reduction (`quantile(X, (q05 = …, …); dims)`, `hdi`)
# beside `mean`. Such a field fans out on its own (`q_q05`, …), exactly as it does when
# it comes first and `_wideschema_dispatch` sees a TreeData representative -- field
# order must not decide whether a record melts (snag treearrays-one-w-9e960978: with
# `mean` first the schema advertised one `q` column of records and reading it threw).
_wideschemaleaf(etypes::NamedTuple) =
    any(T -> T <: TreeData, values(etypes)) ? _schemafanout(etypes) : _schematerminalfanout(etypes, identity)

# every field bottoms out to a terminal value HERE simultaneously (assumed,
# per the STRUCTURAL-kind caveat above) -- `extractor` gets each field's OWN
# concrete terminal type (the one place a plain-array-element `eltype(...)`
# and a bare-scalar direct type differ).
function _schematerminalfanout(ftypes::NamedTuple{names}, extractor) where names
    fname = first(names)
    T = extractor(ftypes[fname])
    rest = NamedTuple{Base.tail(names)}(Base.tail(values(ftypes)))
    restnames, resttypes = _schematerminalfanout(rest, extractor)
    ((fname, restnames...), (T, resttypes...))
end
_schematerminalfanout(ftypes::NamedTuple{()}, extractor) = ((), ())

# fields have diverged (a terminal value, or a nested record) -- fan out
# field-by-field via `_fieldschema` (which already recurses fully for a
# TreeData field, or returns a single named `:value` type otherwise),
# prefixing each field's own sub-names.
function _schemafanout(ftypes::NamedTuple{names}) where names
    fname = first(names)
    subnames, subtypes = _fieldschema(ftypes[fname])
    rest = NamedTuple{Base.tail(names)}(Base.tail(values(ftypes)))
    restnames, resttypes = _schemafanout(rest)
    ((map(nm -> _prefixname(fname, nm), subnames)..., restnames...), (subtypes..., resttypes...))
end
_schemafanout(ftypes::NamedTuple{()}) = ((), ())

# ===================== row plans =====================
# How a flat row index `i` decodes into a per-level position tuple `idx`.
# ONE arity for the whole tree (K row-varying slots, type-determined -- see
# `_zerodims`), but two row-space SHAPES:
#
#   `DensePlan`  -- the row space is a Cartesian PRODUCT of `dims`. This is
#       the rectangular case and it is byte-identical to what this adapter
#       did before ragged support: `CartesianIndices(dims)[i]`, Julia's own
#       column-major order (the outermost/first entry varies FASTEST).
#
#   `RaggedPlan` -- an array/tuple-of-TreeData boundary whose siblings have
#       DIFFERENT row counts, so no product exists. CSR offsets: element `k`
#       owns rows `offsets[k]+1 : offsets[k+1]`, and `plans[k]` decodes
#       within it. Total rows = `last(offsets)` = `sum(length, leaves)`,
#       exactly the row count a long melt of ragged data must have.
#       Order here is outer-SLOWEST (each element's rows are contiguous),
#       the only order a CSR table can serve cheaply. Row ORDER is not part
#       of the Tables.jl contract and no test pins one down (see `_plan`'s
#       note below), so the two shapes are free to differ; what MUST hold --
#       and does, since every column of one `Tables.columns` call decodes
#       through the SAME plan object -- is that all columns agree row-for-row.
#
# Cost: a `RaggedPlan` allocates ONE `Int` per sibling, once per
# `Tables.columns` call. That is O(ragged-axis extent), not O(rows), and it
# is inherent to raggedness rather than an implementation shortcut: with
# per-sibling lengths that differ, random-access row decode needs the offset
# table (the alternative is an O(siblings) scan per element access). Leaf
# DATA is still never touched, copied, or materialized -- the lazy invariant
# the rectangular path holds to O(depth) holds here to O(structure).
struct DensePlan{K}
    dims::NTuple{K,Int}
end
struct RaggedPlan{K,C}
    csize::NTuple{K,Int}     # the ragged container's OWN array size
    offsets::Vector{Int}     # length N+1, cumulative row counts (offsets[1] == 0)
    plans::C                 # one sub-plan per element, in linear order
end

_nrows(p::DensePlan) = prod(p.dims; init=1)
_nrows(p::RaggedPlan) = @inbounds p.offsets[end]

# arity: how many idx slots this plan fills (identical across a RaggedPlan's
# siblings -- guaranteed by the one-layout precondition `_meltschema` enforces)
_arity(::DensePlan{K}) where K = K
_arity(p::RaggedPlan{K}) where K = K + _arity(first(p.plans))

_decodeplan(p::DensePlan, i::Int) = Tuple(CartesianIndices(p.dims)[i])
function _decodeplan(p::RaggedPlan, i::Int)
    k = searchsortedlast(p.offsets, i - 1)          # which sibling owns row i
    @inbounds (Tuple(CartesianIndices(p.csize)[k])..., _decodeplan(_atposition(p.plans, k), i - p.offsets[k])...)
end

# structural equality -- used where sibling/field row spaces must coincide
# (record fields lay out side by side over ONE shared row space).
_planequal(a::DensePlan, b::DensePlan) = a.dims == b.dims
_planequal(a::RaggedPlan, b::RaggedPlan) =
    a.csize == b.csize && a.offsets == b.offsets && all(map(_planequal, a.plans, b.plans))
_planequal(a, b) = false

Tables.istable(::Type{<:TreeData}) = true
Tables.columnaccess(::Type{<:TreeData}) = true
Tables.columnnames(X::TreeData) = _meltschema(X)[1]
Tables.schema(X::TreeData) = Tables.Schema(_meltschema(X)...)

# ===================== lazy view columns =====================
# Three concrete column types (dispatch by type, never a runtime kind tag).
# Every column is a concrete-eltype `AbstractVector` computed on access --
# nothing is ever assembled/densified ahead of a consumer's own `collect`/
# `rowtable`/JSON-materialization call.

# A fixed dim's constant column -- ignores the row index entirely. The
# degenerate view: O(1) storage regardless of row count.
struct ConstColumn{T} <: AbstractVector{T}
    value::T
    len::Int
end
Base.size(c::ConstColumn) = (c.len,)
Base.getindex(c::ConstColumn, i::Int) = c.value
Base.IndexStyle(::Type{<:ConstColumn}) = IndexLinear()

# A real axis coordinate OR a record's field-key column -- both are "decode
# row i's position along axis slot `pos` (out of the tree-wide shared
# `rowdims`), look up in a small fixed collection". `values` is `missing`
# for an unlabelled (positional) axis, a TreeDim's coordinate collection for
# a real axis, or a record's field-names tuple for the record-key column.
struct AxisColumn{T,D,P} <: AbstractVector{T}
    values::D
    pos::Int
    plan::P
    len::Int
end
function AxisColumn(values, pos::Int, plan, len::Int)
    T = values === missing ? Int : eltype(values)
    AxisColumn{T,typeof(values),typeof(plan)}(values, pos, plan, len)
end
Base.size(c::AxisColumn) = (c.len,)
function Base.getindex(c::AxisColumn, i::Int)
    idx = _decodeplan(c.plan, i)
    _dimvalue(c.values, idx[c.pos])
end
Base.IndexStyle(::Type{<:AxisColumn}) = IndexLinear()

# ---- per-sibling coordinate columns. `AxisColumn`/`ConstColumn` hold ONE
#      `values` object, read off a representative node. Where siblings carry
#      different values for a dim there is no such object, so these decode the
#      row to its full tree position and WALK to the node the row lands in,
#      reading THAT node's own dim. `FP` (the record fields the walk descends
#      through), `S` (how many idx slots enclosing levels claim before the
#      target node) and `D` (the dim's index in that node's `dims` tuple) are
#      baked into the type, so the walk unrolls statically exactly as
#      `_valueat`'s does. `_agreeing` decides per dim which of the two a column
#      is: a per-subject `dose` is read from its own subject on every row,
#      while a `:time` grid the subjects share stays one O(1) `AxisColumn`.
struct WalkAxisColumn{T,TX,P,FP,S,D} <: AbstractVector{T}
    x::TX
    plan::P
    len::Int
end
WalkAxisColumn{T}(x::TreeData, plan, len::Int, ::Val{FP}, ::Val{S}, ::Val{D}) where {T,FP,S,D} =
    WalkAxisColumn{T,typeof(x),typeof(plan),FP,S,D}(x, plan, len)
Base.size(c::WalkAxisColumn) = (c.len,)
function Base.getindex(c::WalkAxisColumn{T,TX,P,FP,S,D}, i::Int) where {T,TX,P,FP,S,D}
    idx = _decodeplan(c.plan, i)
    node = _walkto(c.x, idx, Val(FP), Val(S))
    # the target node's own axes occupy global idx slots S+1 .. S+nax, in
    # `dims` order (`_splitmelt`'s invariant), so dim D sits at slot S+D.
    _dimvalue(TreeArrays.dims(node)[D], idx[S + D])
end
Base.IndexStyle(::Type{<:WalkAxisColumn}) = IndexLinear()

struct WalkConstColumn{T,TX,P,FP,S,D} <: AbstractVector{T}
    x::TX
    plan::P
    len::Int
end
WalkConstColumn{T}(x::TreeData, plan, len::Int, ::Val{FP}, ::Val{S}, ::Val{D}) where {T,FP,S,D} =
    WalkConstColumn{T,typeof(x),typeof(plan),FP,S,D}(x, plan, len)
Base.size(c::WalkConstColumn) = (c.len,)
function Base.getindex(c::WalkConstColumn{T,TX,P,FP,S,D}, i::Int) where {T,TX,P,FP,S,D}
    idx = _decodeplan(c.plan, i)
    node = _walkto(c.x, idx, Val(FP), Val(S))
    meta(TreeArrays.dims(node)[D]).values
end
Base.IndexStyle(::Type{<:WalkConstColumn}) = IndexLinear()

# How many leading idx slots choose the node a column reads its value from: a
# pivot may only drop a slot that no coordinate column depends on.
_walkslots(::AbstractVector) = 0
_walkslots(::Union{WalkAxisColumn{T,TX,P,FP,S},WalkConstColumn{T,TX,P,FP,S}}) where {T,TX,P,FP,S} = S

# The single value column -- holds the ROOT TreeData BY REFERENCE (never
# copied) and, on access, decodes row i's full tree-position and walks down
# to the terminal scalar. Mirrors the same structural dispatch `_schema`
# uses, index-driven instead of type-driven-only. `FP` is the tuple of record
# field names this column always descends through -- wide emit's one genuinely
# new mechanism (decision 1kpyu7n): each named field becomes its OWN column.
# It lives in the TYPE because the fields of a record may have different
# types: picking one by a runtime `Symbol` would box every element read
# (measured: ~150 ns and 80 bytes per element on a five-type record). Long-mode
# leaves (no record ancestor) have the empty path. `T` is supplied by the
# caller, which knows it from the build-time recursion.
struct ValueColumn{T,TX,P,FP} <: AbstractVector{T}
    x::TX
    plan::P
    len::Int
end
ValueColumn{T}(x::TreeData, plan, len::Int, ::Val{FP}) where {T,FP} =
    ValueColumn{T,typeof(x),typeof(plan),FP}(x, plan, len)
Base.size(c::ValueColumn) = (c.len,)
Base.getindex(c::ValueColumn{T,TX,P,FP}, i::Int) where {T,TX,P,FP} =
    _valueat(c.x, _decodeplan(c.plan, i), Val(FP))
Base.IndexStyle(::Type{<:ValueColumn}) = IndexLinear()

# ---- compile-time-specialized tuple head/tail (the type-stability fold-in
#      -- a runtime `idx[m+1:end]` range-slice returns a variable-length
#      Tuple and allocates; dropping via `Base.tail` recursion on a `Val`
#      keeps every intermediate tuple's length statically known). ----
_naxval(::Type{<:AbstractArray{<:Any,N}}) where N = Val(N)
_naxval(::Type{<:Tuple}) = Val(1)

_taken(t::Tuple, ::Val{N}) where N = ntuple(k -> t[k], Val(N))
_dropn(t::Tuple, ::Val{0}) = t
_dropn(t::Tuple, ::Val{N}) where N = _dropn(Base.tail(t), Val(N - 1))

# ---- the value walk: consumes idx components from the front (unnamed
#      axes) and field names from the front of `FP` (record boundaries)
#      INDEPENDENTLY -- a record consumes ONE name and ZERO idx slots (wide
#      emit: it contributes no row-dim), every other node passes `FP` through
#      unchanged and consumes idx. Mirrors `_schema`'s structural dispatch
#      exactly (same rules, index-driven for unnamed structure, name-driven
#      for named).
_valueat(X::TreeData, idx::Tuple, fp::Val) = _valueat_node(parent(X), idx, fp)

function _valueat_node(p::AbstractArray{<:TreeData}, idx::Tuple, fp::Val)
    v = _naxval(typeof(p))
    _valueat(_atposition(p, _taken(idx, v)), _dropn(idx, v), fp)
end
_valueat_node(p::Tuple{Vararg{TreeData}}, idx::Tuple, fp::Val) = _valueat(p[idx[1]], _dropn(idx, Val(1)), fp)
_valueat_node(p::AbstractArray, idx::Tuple, fp::Val) = _atposition(p, _taken(idx, _naxval(typeof(p))))
_valueat_node(p::Tuple, idx::Tuple, fp::Val) = p[idx[1]]
_valueat_node(p::NamedTuple, idx::Tuple, ::Val{FP}) where FP = _valueat_field(p[first(FP)], idx, Val(Base.tail(FP)))
_valueat_node(p::TreeData, idx::Tuple, fp::Val) = _valueat(p, idx, fp)   # bookkeeping wrapper -- consumes nothing
_valueat_node(p, idx::Tuple, fp::Val) = p                                # scalar leaf terminal

_valueat_field(v::TreeData, idx::Tuple, fp::Val) = _valueat(v, idx, fp)
_valueat_field(v, idx::Tuple, fp::Val) = v

# ---- the PARTIAL walk: `_valueat`'s descent, stopped after `S` idx slots
#      have been consumed -- i.e. AT the node whose own dims a
#      `WalkAxisColumn`/`WalkConstColumn` must read. `S` is a build-time
#      constant, and `_nax(typeof(p))` folds from the type, so `Val(S - …)`
#      stays a compile-time subtraction and the whole walk inlines.
_walkto(X::TreeData, idx::Tuple, fp::Val, ::Val{0}) = _walkto_zero(parent(X), X, idx, fp)
# At zero remaining idx slots the walk is AT its target node -- except through
# a record, which consumes field names and ZERO idx slots: a Walk column
# for an axis directly inside a root-level record (S == 0, FP ≠ ()) must
# still descend to the field, or it reads the RECORD's dims instead of the
# field's (snag ragged-reduced-e-8494abd7: `TypeError ... expected String, got
# Symbol`). An empty path returns the node.
_walkto_zero(p::NamedTuple, X::TreeData, idx::Tuple, ::Val{FP}) where FP =
    FP === () ? X : _walkto(p[first(FP)], idx, Val(Base.tail(FP)), Val(0))
_walkto_zero(p, X::TreeData, idx::Tuple, fp::Val) = X
_walkto(X::TreeData, idx::Tuple, fp::Val, s::Val) = _walkto_node(parent(X), idx, fp, s)

function _walkto_node(p::AbstractArray{<:TreeData}, idx::Tuple, fp::Val, ::Val{S}) where S
    v = _naxval(typeof(p))
    _walkto(_atposition(p, _taken(idx, v)), _dropn(idx, v), fp, Val(S - _nax(typeof(p))))
end
_walkto_node(p::Tuple{Vararg{TreeData}}, idx::Tuple, fp::Val, ::Val{S}) where S =
    _walkto(p[idx[1]], _dropn(idx, Val(1)), fp, Val(S - 1))
_walkto_node(p::NamedTuple, idx::Tuple, ::Val{FP}, s::Val) where FP =
    _walkto(p[first(FP)], idx, Val(Base.tail(FP)), s)
_walkto_node(p::TreeData, idx::Tuple, fp::Val, s::Val) = _walkto(p, idx, fp, s)

# ---- which of a node's own dims may one representative stand for? `_walkto`
#      over EVERY position instead of one row's: `ref` is the representative's
#      `dims`, and entry D of the result says whether each node a row can land
#      in carries the same values for dim D. That is exactly when a `Walk*`
#      column would return the same label from every node, so the O(1) shared
#      column is sound by construction -- for axes and fixed dims alike, below
#      ragged boundaries and inside records too. A sibling that differs only in
#      a fixed value (subjects on one time grid with their own `dose`) is caught
#      here; it used to melt under the representative's value.
#
#      Streams the siblings (no per-sibling allocation: `Tables.columns` must
#      stay flat as a container grows) in one pass per tree level, and stops as
#      soon as no live dim still agrees. `live` starts false for ghosts, which
#      emit no column. Never touches leaf data. Labels compare through
#      `_poolcoordsagree`: `===` first, so a shared label object costs O(1).
_agreeing(X::TreeData, ref::Tuple, fp::Val, s::Val) =
    _agreeing(X, map(d -> _dimkind(d) !== :ghost, ref), ref, fp, s)
_agreeing(X::TreeData, live, ref, fp::Val, ::Val{0}) = _agreeing_zero(parent(X), X, live, ref, fp)
_agreeing_zero(p::NamedTuple, X, live, ref, ::Val{FP}) where FP =
    FP === () ? _agreeing_own(X, live, ref) : _agreeing(p[first(FP)], live, ref, Val(Base.tail(FP)), Val(0))
_agreeing_zero(p, X, live, ref, fp::Val) = _agreeing_own(X, live, ref)
_agreeing_own(X, live, ref) =
    map((l, d, r) -> l && _poolcoordsagree(meta(d).values, meta(r).values), live, TreeArrays.dims(X), ref)

_agreeing(X::TreeData, live, ref, fp::Val, s::Val) = _agreeing_node(parent(X), live, ref, fp, s)
function _agreeing_node(p::_TreeSeq, live::NTuple{N,Bool}, ref, fp::Val, ::Val{S}) where {N,S}
    for x in p
        any(live) || break
        live = _agreeing(x, live, ref, fp, Val(S - _nax(typeof(p))))::NTuple{N,Bool}
    end
    live
end
_agreeing_node(p::NamedTuple, live, ref, ::Val{FP}, s::Val) where FP =
    _agreeing(p[first(FP)], live, ref, Val(Base.tail(FP)), s)
_agreeing_node(p::TreeData, live, ref, fp::Val, s::Val) = _agreeing(p, live, ref, fp, s)

# ---- zero-row trees: the empty ragged nesting. ----
#      `_plan` and `_buildcolumns` each descend through ONE
#      REPRESENTATIVE child (`first(p)`) at every array/tuple-of-TreeData
#      boundary. An EMPTY such boundary -- what a product-mapped sweep must
#      emit for a cell with no data, `TreeData(typeof(leaf)[], :assay => String[])`
#      -- has no representative, so each of those `first` calls threw a bare
#      `BoundsError`. TreeArrays PRODUCES this value itself: reducing the
#      perfectly meltable `TreeData(Float64[], :assay => String[])` over any dim
#      yields an empty ragged array its OWN melt then could not consume.
#
#      An empty node contributes ZERO rows, and zero rows need no coordinates at
#      all -- only column NAMES and TYPES, which `_schema` already derives from
#      the TYPE alone. So the instance walk only has to stay TOTAL and report the
#      right row ARITY: `_zerodims` mirrors `_plan`'s recursion over the
#      element TYPE, emitting a 0 for every row-varying slot. An empty node's
#      child EXTENTS are genuinely unknowable (an array's size is not in its
#      type) and also irrelevant -- `prod(rowdims) == 0` either way, so no row
#      index is ever decoded through them. Only the arity matters, and that IS
#      in the type.
_zerodims(::Type{T}) where T<:TreeData = _zerodims_node(_parentof(T))
_zerodims_node(::Type{P}) where P<:AbstractArray{<:TreeData} = (ntuple(_ -> 0, _nax(P))..., _zerodims(eltype(P))...)
_zerodims_node(::Type{P}) where P<:Tuple{TreeData,Vararg{TreeData}} = (0, _zerodims(eltype(P))...)   # "at least one" -- see `_eltype` (types.jl)
_zerodims_node(::Type{P}) where P<:AbstractArray = ntuple(_ -> 0, _nax(P))
_zerodims_node(::Type{P}) where P<:Tuple = (0,)
_zerodims_node(::Type{P}) where P<:NamedTuple = _zerodims_field(fieldtype(P, 1))   # wide emit: a record adds no row-dim
_zerodims_node(::Type{P}) where P<:TreeData = _zerodims(P)                          # bookkeeping wrapper
_zerodims_node(::Type{P}) where P = ()                                              # scalar leaf terminal
_zerodims_field(::Type{F}) where F<:TreeData = _zerodims(F)
_zerodims_field(::Type{F}) where F = ()

# ---- rowdims: one integer per row-varying dim (real axes), in nesting order
#      (outermost first). Row index i (1-based, 1:prod(rowdims)) maps to a
#      per-level position tuple via native `CartesianIndices(rowdims)` --
#      Julia's own column-major convention, the outermost/first entry varies
#      fastest. Every column of one `Tables.columns` call decodes `i` via the
#      identical plan, so all columns agree row-for-row by construction.
#      Tables.jl does not mandate a row order; value-equivalence tests compare
#      row SETS.
#
#      A plan is about SHAPE only (sizes, lengths, record fields), and it is
#      computed at every array/tuple-of-TreeData and record boundary -- the only
#      places sibling instances can diverge. Unequal child row counts route the
#      boundary to a `RaggedPlan` (CSR offsets) instead of a `DensePlan`.
#      Whether siblings of one shape also agree on their COORDINATES is a
#      per-dim question about the columns, not about the row space: `_agreeing`
#      answers it where a column is built.
# A node's row plan, plus the representative child's own `PlanNode`, so the
# column builder can descend without recomputing anything.
struct PlanNode{P,C}
    plan::P
    child::C
end

_plan(X::TreeData) = _plan_node(parent(X))

_plan_node(p::AbstractArray) = PlanNode(DensePlan(size(p)), nothing)      # plain array leaf
_plan_node(p::Tuple) = PlanNode(DensePlan((length(p),)), nothing)         # plain tuple leaf
_plan_node(p::TreeData) = _plan(p)                                        # bookkeeping wrapper -- 0 own dims
_plan_node(p) = PlanNode(DensePlan(()), nothing)                          # scalar leaf terminal

function _plan_node(p::AbstractArray{<:TreeData})
    # No representative, and none needed -- `size(p)` already carries a 0 (see
    # `_zerodims`), so `_nrows` is 0 and `_buildcolumns` returns
    # `_emptycolumns` before anything ever reads `.child`.
    #
    # This branch's `child::Nothing` is what makes THIS method's return type a
    # small `Union` (the populated branch's child is a `PlanNode`), which costs
    # one box + one dynamic dispatch per `Tables.columns` call on an
    # array-of-`TreeData` root. Deliberately left: it is O(1) and flat in both
    # sibling count and row count (measured 32 bytes at 1 and at 5000
    # siblings), whereas every way to unify the two branches either invents a
    # representative for an empty container or re-walks the subtree per
    # structural node. The costs the Delta A gate guards -- per-sibling and
    # per-row -- are unaffected.
    isempty(p) && return PlanNode(DensePlan((size(p)..., _zerodims(eltype(p))...)), nothing)
    _plan_container(p, size(p))
end
_plan_node(p::Tuple{Vararg{TreeData}}) = _plan_container(p, (length(p),))

# The one place a tree can be ragged. Streams the sibling scan rather than
# `map`ping it into a Vector: the uniform path must stay allocation-flat as
# the sibling count scales (the Delta A acceptance gate scales a record tree
# to 5000 siblings). The ragged path builds its offset table and per-sibling
# plans, which is O(siblings) by necessity.
function _plan_container(p, csize)
    rep = _repplan(p)
    if rep.plan isa DensePlan && all(x -> _planequal(_plan(x).plan, rep.plan), p)
        return PlanNode(DensePlan((csize..., rep.plan.dims...)), rep)
    end
    plans = map(x -> _plan(x).plan, p)
    offsets = Vector{Int}(undef, length(p) + 1)
    offsets[1] = 0
    for (k, pl) in enumerate(plans)
        offsets[k + 1] = offsets[k] + _nrows(pl)
    end
    PlanNode(RaggedPlan(csize, offsets, plans), rep)
end

# The representative owns ≥1 row: the build descends through it BY INSTANCE, and
# an empty subtree bottoms out at an empty boundary with no `first` to read
# (snag ragged-reduced-e-8494abd7: an empty FIRST sibling threw a bare
# `BoundsError`). The build side names the same element via `_repidx`, so plan
# and build agree on it. All-empty keeps `first` -- total rows are 0 and
# `_buildcolumns` short-circuits before anything descends.
function _repplan(p)
    rep = _plan(first(p))
    _nrows(rep.plan) > 0 && return rep
    for x in p
        k = _plan(x)
        _nrows(k.plan) > 0 && return k
    end
    rep
end

function _plan_node(p::NamedTuple)
    # `all(map(f, kids))`, not `all(f, kids)`: `kids` is a possibly
    # heterogeneous tuple, and only the `map` spelling unrolls (this walk runs
    # once per sibling).
    kids = map(_fieldplan, values(p))
    rep = first(kids)
    all(map(k -> _planequal(k.plan, rep.plan), kids)) ||
        error("TreeArrays Tables adapter: record fields $(keys(p)) have inconsistent shape -- a record's fields lay out side by side over ONE shared row space, so fields of differing shape are not representable (regular/rectangular only). Melt each field on its own (one `TreeTable` per field -- e.g. one table per response).")
    _checkfieldcoords(p)
    rep   # wide emit: the record contributes NO row-dim of its own (decision 1kpyu7n) -- fields become
          # columns, not extra rows, and their (validated-identical) shape is the record's
end
_fieldplan(v::TreeData) = _plan(v)
_fieldplan(v) = PlanNode(DensePlan(()), nothing)

# ---- record fields must carry the SAME coordinates (snag treearrays-one-w-9e960978).
#      A record's fields share ONE row space, and every axis/fixed column above the
#      point where the fields diverge in kind is read off the FIRST field (`wfp`,
#      `_buildwide_parent`). So a second field whose labels are reordered or different
#      (`(mean = mean(X; dims=:draw), other = mean(Y; dims=:draw))` with `Y` labelled
#      differently) would melt its values under the first field's labels -- a
#      valid-looking wrong table (decision 16fwcnx). Until a64be4f this refused by name;
#      that commit routed record fields through the per-row walk that is right for
#      SIBLINGS (each owns its rows) but not for fields (they share rows). Compared:
#      every live (axis or fixed) dim's name, kind and values, at every position, down
#      to where the fields stop sharing structure. Ghosts emit no column and may differ
#      (a raw `observed` tree beside a reduction). Plain scalar fields carry nothing to
#      compare, so a record of scalars -- every reduction's per-slice leaf -- costs
#      nothing here.
# Numeric views share this check, with the full dimensions of each promoted
# nested record. Tables keep nested field names as separate column prefixes.
function _checkfieldcoords(p::NamedTuple, fielddims=dims, source="TreeArrays Tables adapter")
    rep = first(values(p))
    all(map(v -> _coordsame(v, rep, fielddims), values(p))) && return nothing
    k = findfirst(v -> !_coordsame(v, rep, fielddims), values(p))
    bad = keys(p)[k]
    d = _coorddiff(fielddims(values(p)[k]), fielddims(rep))
    what = d === nothing ? "their coordinates" : "dim `:$d`'s coordinates"
    error("$source: record field `:$bad` disagrees with field `:$(first(keys(p)))` on " *
          "$what. Align all fields to the same labels in the same order, or use each field separately.")
end

_coordsame(a::TreeData, b::TreeData, fielddims=dims) =
    _coorddiff(fielddims(a), fielddims(b)) === nothing && _childcoordsame(parent(a), parent(b))
_coordsame(a, b, fielddims=dims) = true   # a plain scalar field: no coordinates (the shape check already ran)

_livesig() = ()
_livesig(d::TreeDim, rest::TreeDim...) = _dimkind(d) === :ghost ? _livesig(rest...) :
    (name(d) => (_dimkind(d), meta(d).values), _livesig(rest...)...)

function _childcoordsame(p::_TreeSeq, q::_TreeSeq)
    length(p) == length(q) || return false
    for (x, y) in zip(p, q)
        _coordsame(x, y) || return false
    end
    true
end
_childcoordsame(p::TreeData, q::TreeData) = _coordsame(p, q)   # bookkeeping wrappers
_childcoordsame(p, q) = true   # plain leaves, nested records (each nested field melts its own prefixed columns), or fields diverging in kind here

# Compare in order so swapping two axes with equal lengths names the offending
# dimension too. Identical label sequences can use different container types.
function _coorddiff(a::Tuple, b::Tuple)
    sa, sb = _livesig(a...), _livesig(b...)
    _sigmatch(sa, sb) && return nothing
    for ((na, (ka, va)), (nb, (kb, vb))) in zip(sa, sb)
        na === nb && ka === kb && _poolcoordsagree(va, vb) || return na
    end
    length(sa) > length(sb) && return first(sa[length(sb) + 1])
    length(sb) > length(sa) && return first(sb[length(sa) + 1])
    nothing
end

# `===` on a freshly-built `name => (kind, values)` pair still hits the O(1)
# fast path when `values` is a shared/hoisted object: `Pair`/`Tuple` are
# immutable, so Julia's `===` (egal) on them recurses structurally
# field-by-field rather than requiring literal same-allocation identity.
# `isequal`, not `==`: no three-valued `missing` propagation and no
# `NaN != NaN`, so an independently built but equal label set agrees.
_sigmatch(a, b) = a === b || isequal(a, b)

# ---- building the columns: mirrors `_ownschema`+`_childschema`'s dispatch
#      exactly, threading (ctx, offset, pn, fp) instead of accumulating
#      (names, types). `offset` is how many leading idx slots enclosing
#      levels have already claimed; `pn` is the current node's `PlanNode`; `fp`
#      is the `Val` of the record field names enclosing levels have committed to
#      (empty outside any record). Every column returned is a lazy view struct
#      built in O(structure) -- no Vector is ever allocated to hold row DATA
#      here; materialization happens only at a consumer's own
#      `rowtable`/`columntable`/`collect` call. ----
# The invariant part of a build: the root every `ValueColumn`/`Walk*` column
# walks from, the tree-wide row plan every column decodes through, and the
# row count.
struct BuildCtx{R,P}
    root::R
    plan::P
    n::Int
end

function _buildcolumns(X::TreeData)
    # The schema validation runs HERE, not at the `Tables.columns(::TreeData)`
    # entry point, because `_buildcolumns` has more than one caller: `TreeTable`
    # with no `wide=` dispatches straight to it, and the `wide=` pivot builds the
    # long columns through it too. One call -- type-only wherever the type
    # answers, O(structure) below a non-concrete boundary -- covers every door.
    _meltschema(X)
    pn = _plan(X)
    n = _nrows(pn.plan)
    n == 0 && return _emptycolumns(X)
    names, cols = _buildnode(BuildCtx(X, pn.plan, n), X, parent(X), 0, pn, Val(()))
    NamedTuple{names}(cols)
end

# ---- column emission for ONE node's own dims: its first `NAX` dims are row
#      axes, the fixed dims among the rest are constants, ghosts emit nothing.
#      A dim every node agrees on is one O(1)-storage shared column; any other is
#      re-read per row from the node the row lands in (`_agreeing`). `offset`
#      doubles as the Walk* columns' `S`, and a dim's index in the node's own
#      `dims` tuple as their `D`.
function _owncols(ctx::BuildCtx, alldims::Tuple, ::Val{NAX}, offset, fp::Val) where NAX
    axdims, fixed = _splitmelt(alldims, NAX)
    agree = _agreeing(ctx.root, alldims, fp, Val(offset))
    axcols = ntuple(k -> agree[k] ?
                         AxisColumn(meta(axdims[k]).values, offset + k, ctx.plan, ctx.n) :
                         WalkAxisColumn{_axistype(typeof(axdims[k]))}(ctx.root, ctx.plan, ctx.n, fp, Val(offset), Val(k)),
                    Val(NAX))
    fixcols = _fixedcols(ctx, alldims, _fixedidxs(alldims, k -> k > NAX), agree, offset, fp)
    ((map(name, axdims)..., map(name, fixed)...), (axcols..., fixcols...))
end

_fixedidxs(alldims, keep) = Tuple(k for k in eachindex(alldims) if keep(k) && _dimkind(alldims[k]) === :fixed)
_fixedcols(ctx, alldims, fixidx, agree, offset, fp::Val) =
    map(k -> agree[k] ?
             ConstColumn(meta(alldims[k]).values, ctx.n) :
             WalkConstColumn{_fixedtype(typeof(alldims[k]))}(ctx.root, ctx.plan, ctx.n, fp, Val(offset), Val(k)),
        fixidx)

# Zero rows: SOME axis (or ragged nesting) below has length 0, so `_buildnode`'s
# representative walk (`first(p)`, `first(values(fields))`) has nothing to descend into
# at that level. It also has nothing to DO: no row index will ever be decoded. Emit the
# type-derived schema as zero-length, concretely-typed vectors -- a lazy view column
# carries no information at length 0, so this is not an eager densification (there is no
# row DATA to densify), and it keeps `Tables.columns` TOTAL on every tree
# `Tables.schema` accepts. Both read `_meltschema`, so the names/types here are the exact
# ones `Tables.schema` reports -- the two cannot drift.
function _emptycolumns(X::TreeData)
    names, types = _meltschema(X)
    NamedTuple{names}(map(T -> T[], types))
end

_joincols((n1, c1), (n2, c2)) = ((n1..., n2...), (c1..., c2...))

function _buildnode(ctx::BuildCtx, X::TreeData, p::Union{AbstractArray,Tuple}, offset, pn, fp::Val)
    nax = _nax(typeof(p))
    _joincols(_owncols(ctx, TreeArrays.dims(X), Val(nax), offset, fp),
              _buildchild(ctx, p, offset + nax, pn, fp))
end
# wide emit (decision 1kpyu7n): every field becomes its OWN column-group,
# name-prefixed, sharing the record's row plan (the record itself contributes
# NO row-dim -- see `_plan_node(::NamedTuple)`). Fields are validated
# consistent (sizes, and every live dim's name, kind and values --
# scope-fork 2) by `_plan` BEFORE `_buildcolumns` ever starts, so no
# re-validation happens here; heterogeneous field TYPES are fine (decision
# 1vbt15w) since each field gets its own concretely-typed column(s), never a
# shared/boxed one.
#
# `wfp` is the field path a SHARED column must use if it has to walk: shared
# columns deliberately do not append a field name (that is what makes them
# shared), but `_walkto` still has to pick SOME field to descend through at
# this record. Every field agrees on the dim in question -- that is the
# precondition for sharing it -- so the representative's name is the correct
# and cheapest choice.
function _buildnode(ctx::BuildCtx, X::TreeData, p::NamedTuple{names}, offset, pn, fp::Val{FP}) where {names,FP}
    alldims = TreeArrays.dims(X)
    recname = name(outerdim(X))
    own = filter(d -> name(d) !== recname, alldims)
    for d in own
        _dimkind(d) === :axis || continue
        _verifycontaineraxis(d, first(values(p)))   # values must agree with the rep field
    end
    shared = _sharedfixednames(typeof(p))
    for d in own
        _dimkind(d) === :fixed && name(d) in shared && _verifycontainerfixed(d, first(values(p)))
    end
    fixed = _flatfixed(filter(d -> _dimkind(d) !== :axis && !(name(d) in shared), own))
    fixidx = _fixedidxs(alldims, k -> name(alldims[k]) !== recname && !(name(alldims[k]) in shared))
    fixcols = _fixedcols(ctx, alldims, fixidx, _agreeing(ctx.root, alldims, fp, Val(offset)), offset, fp)
    _joincols((map(name, fixed), fixcols), _buildwide(ctx, p, offset, pn, fp, Val((FP..., first(names)))))
end
_buildnode(ctx::BuildCtx, X::TreeData, p, offset, pn, fp::Val) =   # bookkeeping wrapper (p::TreeData) or scalar leaf
    _joincols(_owncols(ctx, TreeArrays.dims(X), Val(0), offset, fp), _terminalbuild(ctx, p, offset, pn, fp))

# ---- wide fan-out, de-duplicated: fields validated structurally identical
#      (by `_plan`, scope-fork 2 included) share
#      their axis/fixed columns -- built ONCE from a representative field,
#      not once per field -- and per-field divergence (prefixed columns)
#      only starts at the point fields ACTUALLY differ: a terminal value
#      (own concrete type per field) or a nested record (own fan-out per
#      field). Without this, N fields walking the SAME deeper axis would
#      each independently re-emit that axis as N byte-identical columns
#      (e.g. 5 stat fields sharing one population/posterior axis pair would
#      otherwise produce 5 redundant `<field>_population` columns instead of
#      one shared `population`). `fields` threads the CURRENT node for every
#      sibling field in parallel with `rep` (any one of them, used only to
#      decide dispatch/read shared dims -- by the pre-validated invariant
#      every field would give the identical answer here).
_buildwide(ctx::BuildCtx, fields::NamedTuple, offset, pn, fp::Val, wfp::Val) =
    _buildwide_dispatch(ctx, fields, first(values(fields)), offset, pn, fp, wfp)

# A plain field beside a wrapped one shares nothing below here, whichever comes first --
# the same bypass `_wideschema_dispatch` takes, so the schema and the columns agree.
_buildwide_dispatch(ctx::BuildCtx, fields::NamedTuple, rep::TreeData, offset, pn, fp::Val, wfp::Val) =
    all(map(v -> v isa TreeData, values(fields))) ?
        _buildwide_parent(ctx, fields, rep, parent(rep), offset, pn, fp, wfp) :
        _buildfanout(ctx, fields, offset, pn, fp)
_buildwide_dispatch(ctx::BuildCtx, fields::NamedTuple, rep, offset, pn, fp::Val, wfp::Val) =   # rep is a plain scalar -- every field is independently a terminal NOW
    _buildfanout(ctx, fields, offset, pn, fp)

function _buildwide_parent(ctx::BuildCtx, fields::NamedTuple, rep::TreeData, p::Union{AbstractArray,Tuple}, offset, pn, fp::Val, wfp::Val)
    nax = _nax(typeof(p))
    _joincols(_owncols(ctx, TreeArrays.dims(rep), Val(nax), offset, wfp),
              _buildwidechild(ctx, fields, p, offset + nax, pn, fp, wfp))
end
_buildwide_parent(ctx::BuildCtx, fields::NamedTuple, rep::TreeData, p::TreeData, offset, pn, fp::Val, wfp::Val) =   # bookkeeping wrapper -- peel through per field, keep sharing
    _buildwide(ctx, map(parent, fields), offset, pn, fp, wfp)
_buildwide_parent(ctx::BuildCtx, fields::NamedTuple, rep::TreeData, p::NamedTuple, offset, pn, fp::Val, wfp::Val) =   # a nested record -- fields may genuinely diverge in TYPE here (heterogeneity allowed), fan out fully
    _buildfanout(ctx, fields, offset, pn, fp)
_buildwide_parent(ctx::BuildCtx, fields::NamedTuple, rep::TreeData, p, offset, pn, fp::Val, wfp::Val) =   # a scalar terminal held by a (possibly fixed-dim-bearing) TreeData -- share the fixed dims once, fan out only the terminal value
    _joincols(_owncols(ctx, TreeArrays.dims(rep), Val(0), offset, wfp),
              _buildterminalfanout(ctx, fields, v -> typeof(parent(v)), fp))

function _buildwidechild(ctx::BuildCtx, fields::NamedTuple, p::_TreeSeq, offset, pn, fp::Val, wfp::Val)
    k = _repidx(length(p), pn.plan)   # one index serves every field -- fields are `_planequal`, so this level's offsets are identical across them
    _buildwide(ctx, map(v -> _atposition(parent(v), k), fields), offset, pn.child, fp, wfp)
end
_buildwidechild(ctx::BuildCtx, fields::NamedTuple, p::Union{AbstractArray,Tuple}, offset, pn, fp::Val, wfp::Val) =
    _anytreeelt(fields) ? _buildmixedleaf(ctx, fields, offset, pn, fp) :
                          _buildterminalfanout(ctx, fields, v -> eltype(parent(v)), fp)

# The build twin of `_wideschemaleaf`: the representative field holds plain values, another
# holds TreeData elements (records). Fan every field out on its own from one representative
# position -- what `_buildwidechild(::AbstractArray{<:TreeData})` does when the record-valued
# field comes first -- handing the record fields the plan of the first TreeData element.
_anytreeelt(fields::NamedTuple) = any(map(v -> eltype(parent(v)) <: TreeData, values(fields)))
function _buildmixedleaf(ctx::BuildCtx, fields::NamedTuple, offset, pn, fp::Val)
    k = _repidx(length(parent(first(values(fields)))), pn.plan)
    els = map(v -> _atposition(parent(v), k), fields)
    tel = els[findfirst(x -> x isa TreeData, values(els))]
    _buildfanout(ctx, els, offset, _plan(tel), fp)
end

# every field bottoms out to a terminal value HERE simultaneously (guaranteed
# by the pre-validated shared-rowdims invariant) -- each field's OWN concrete
# type (via `ttype`, the one place a plain-array-element `eltype(parent(v))`
# and a bare-scalar `typeof(parent(v))` differ) becomes its own `ValueColumn`.
_buildterminalfanout(ctx::BuildCtx, fields::NamedTuple{names}, ttype, ::Val{FP}) where {names,FP} =
    _joincols(((first(names),), (ValueColumn{ttype(first(values(fields)))}(ctx.root, ctx.plan, ctx.n, Val((FP..., first(names)))),)),
              _buildterminalfanout(ctx, _tailfields(fields), ttype, Val(FP)))
_buildterminalfanout(ctx::BuildCtx, fields::NamedTuple{()}, ttype, fp::Val) = ((), ())
_tailfields(p::NamedTuple{names}) where names = NamedTuple{Base.tail(names)}(Base.tail(values(p)))

# fields have diverged (a terminal value, or a nested record) -- recurse
# field-by-field via `NamedTuple{names}`'s own `names` tuple (field COUNT is
# static, so this is compile-time-specialized recursion, matching
# `_taken`/`_dropn`'s existing tuple-recursion idiom -- no intermediate
# Vector accumulator). Every field independently re-derives whatever OWN
# axis/fixed structure it still has below this point -- correct (per-field
# structure can genuinely differ once fields have diverged, e.g. a nested
# record's own further fields), just no longer de-duplicated -- there is
# nothing left to de-duplicate against once fields disagree in KIND.
function _buildfanout(ctx::BuildCtx, p::NamedTuple{names}, offset, pn, fp::Val{FP}) where {names,FP}
    fname = first(names)
    # `pn` is the FIELDS' shared node: all fields are `_planequal`, so the
    # representative's stands for every one. Scalar fields ignore it.
    subnames, subcols = _buildfield(ctx, first(values(p)), offset, pn, Val((FP..., fname)))
    _joincols((map(nm -> _prefixname(fname, nm), subnames), subcols),
              _buildfanout(ctx, _tailfields(p), offset, pn, fp))
end
_buildfanout(ctx::BuildCtx, p::NamedTuple{()}, offset, pn, fp::Val) = ((), ())

# Representative INDEX at a child boundary: the first sibling owning ≥1 row
# (the build-time twin of `_repplan`'s rule -- both must name the same
# element, since `pn.child` is THAT element's node). Dense siblings are
# uniform, so with rows>0 the first is non-empty; a RaggedPlan's offsets name
# the owner without recomputing any plan. `k` is a linear index, matching the
# offsets/`plans` order `_decodeplan` uses. The all-zero fallback is
# unreachable when rows>0 (`_buildcolumns` short-circuits at n==0) and keeps
# the walk total.
_repidx(n::Int, ::DensePlan) = 1
function _repidx(n::Int, plan::RaggedPlan)
    for k in 1:n
        plan.offsets[k + 1] > plan.offsets[k] && return k
    end
    1
end
function _buildchild(ctx::BuildCtx, p::_TreeSeq, offset, pn, fp::Val)
    c = _atposition(p, _repidx(length(p), pn.plan))
    _buildnode(ctx, c, parent(c), offset, pn.child, fp)
end
_buildchild(ctx::BuildCtx, p::Union{AbstractArray,Tuple}, offset, pn, fp::Val) = _valuecol(ctx, eltype(p), fp)

_buildfield(ctx::BuildCtx, v::TreeData, offset, pn, fp::Val) = _buildnode(ctx, v, parent(v), offset, pn, fp)
_buildfield(ctx::BuildCtx, v, offset, pn, fp::Val) = _valuecol(ctx, typeof(v), fp)

_terminalbuild(ctx::BuildCtx, p::TreeData, offset, pn, fp::Val) = _buildnode(ctx, p, parent(p), offset, pn, fp)
_terminalbuild(ctx::BuildCtx, p, offset, pn, fp::Val) = _valuecol(ctx, typeof(p), fp)

_valuecol(ctx::BuildCtx, ::Type{T}, fp::Val) where T = ((:value,), (ValueColumn{T}(ctx.root, ctx.plan, ctx.n, fp),))

Tables.columns(X::TreeData) = _buildcolumns(X)   # validation lives in `_buildcolumns` -- see there
# One method per index type, never one `i::Union{Int,Symbol}`: Tables.jl's own fallbacks
# `getcolumn(x, ::Int)` / `getcolumn(x, ::Symbol)` are each more specific in the index, so a
# Union method is AMBIGUOUS on every call -- e.g. `DataFrame` of a plain Array of TreeData,
# which reads each element through the row interface (snag treedata-getcolu-e82afcfe).
Tables.getcolumn(X::TreeData, i::Int)     = Tables.getcolumn(Tables.columns(X), i)
Tables.getcolumn(X::TreeData, nm::Symbol) = Tables.getcolumn(Tables.columns(X), nm)
Tables.rows(X::TreeData) = Tables.rows(Tables.columns(X))
