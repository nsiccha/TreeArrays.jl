# Scenario sweeps: `map` / `stack` over one `TreeDim` or an `Iterators.product` of them
# (treearrays-use §7a). The exported `setdim` stub that used to live here was removed in
# 0.2.0 (decision 1c2lsko): a 1.0 does not export a function that throws on every call, and
# a lazy re-label / fix-a-dim operation can be added later without a breaking change.

# The coordinate values a dim contributes to a sweep. A dim is swept over exactly
# what it *is*: a collection sweeps its elements, and any other value is a single
# fixed position (the `oni1bc` fixed-vs-axis semantics). A `Ref` is a 0-dimensional
# iterable of that one value, so it contributes ZERO array axes and lands as a
# trailing fixed dim -- also for a `String`, which Base would iterate character by
# character, and a `Symbol`, which it cannot iterate at all. To sweep one value as
# a real length-1 AXIS, pass a 1-tuple: `TreeDim(:schedule, ("s",))`.
#
# An UNLABELLED dim (`values === missing`) is a real axis with no coordinates, so
# there is nothing to sweep. Base's `Iterators.product` reports that as
# `MethodError: no method matching length(::Missing)` from three frames down; say
# what actually went wrong instead. A REDUCED dim has no coordinates left either.
_sweepvalues(d::TreeDim) = _sweepvalues(name(d), meta(d).values)
_sweepvalues(n::Symbol, ::Missing) = error(
    "map/stack over a TreeDim sweep: dim `$n` is unlabelled (values === missing), so it has " *
    "no coordinates to sweep. Give it a collection, e.g. `TreeDim(:$n, (20, 200))`."
)
_sweepvalues(n::Symbol, ::Nothing) = error(
    "map/stack over a TreeDim sweep: dim `$n` was reduced away, so it has no coordinates to " *
    "sweep. Sweep the dim as it was before the reduction.")
_sweepvalues(::Symbol, values::Union{Tuple,AbstractArray,AbstractRange}) = values
_sweepvalues(::Symbol, value) = Ref(value)

# one dim: a fixed value is one call, not a 0-dimensional array around it
_sweep(f, values) = map(f, values)
_sweep(f, value::Ref) = f(value[])

"""
    map(f, dimension::TreeDim)
    map(f, Iterators.product(dimensions::TreeDim...))

Construct a named scenario grid. A single dimension passes each coordinate to
`f`; a product passes a coordinate tuple in dimension order. Each cell returns
a scalar or a [`TreeData`](@ref). Wrap named tuples as named records. `stack`
accepts the same dimension-sweep forms. Coordinate collections supply array
axes; fixed dimensions supply a callback value without adding an axis.
The result places fixed metadata after its axes, while callback coordinates
stay in the supplied dimension order. Unlabelled or reduced dimensions cannot
be swept.
"""
Base.map(f, iter::TreeDim) = TreeData(_sweep(f, _sweepvalues(iter)), iter)
Base.stack(f, iter::TreeDim) = map(f, iter)
Base.stack(f, iter::Base.Iterators.ProductIterator{<:Tuple{<:TreeDim, Vararg{TreeDim}}}) = map(f, iter)
# Product iteration omits fixed dimensions from its physical array axes, even
# when they occur before or between swept dimensions. Keep metadata in that order.
_sweepdims(ds::Tuple) = (filter(_isaxis, ds)..., filter(d -> !_isaxis(d), ds)...)
# N-generic: `Iterators.product` is arity-generic. Swept dims line up with the
# parent array's axes in order, followed by fixed metadata. Verified at arities 1/3/6/8/10; large
# `db_profile_plot` sweeps 10.
Base.map(f, iter::Base.Iterators.ProductIterator{<:Tuple{<:TreeDim, Vararg{TreeDim}}}) = TreeData(
    map(f, Iterators.product(map(_sweepvalues, iter.iterators)...)), _sweepdims(iter.iterators)...
)
