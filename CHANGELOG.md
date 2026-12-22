# Changelog

All notable changes to TreeArrays.jl are documented here, newest first.

Every landing that adds or changes public API (an export, a macro, a keyword, a
method, or documented behaviour a dependant can rely on) bumps the patch digit
in `Project.toml` and adds its entry under a new heading at the top of this
file. An entry that breaks something a dependant relies on says **Breaking:**
and what to change. Before 1.0 the minor digit is the breaking one in
[semantic versioning](https://semver.org/). A package or app that calls that
API states the version as its floor, for example `[compat] TreeArrays =
"0.1.1"`. An environment that pins an older TreeArrays commit is then refused
when it resolves, instead of failing or silently behaving differently at run
time.

## 0.2.12

- Reducing in steps now describes the same result as reducing in one call. After
  a reduction to one number per leaf, such as
  `mean(X; dims = (:draw, :time))`, a second reduction over `:subject` dropped
  every dim the leaves carried, including a `dose` that all subjects share. Those
  dims now stay on the result, under the 0.2.11 rule: a shared value is kept, one
  that differs is reduced.
- **Breaking:** if such leaves carry a fixed dim and the second reduction keeps an
  axis, for example averaging over replicates while keeping `:subject`, each kept
  position is now a tree with its own `dose`. `parent` of the result used to be a
  plain array of numbers without the doses. Read the numbers from the `value`
  column of its table, or with `map(parent, parent(result))`. A `TreeTable` that
  pivots `:subject` wide now refuses such a result if the doses differ, because one
  row would mix them. Without a fixed dim the result is still a plain numeric array.
- A table of a reduced record has one column for a fixed dim that all its fields
  carry. The record repeats its fields' dims, so tabulating it, for example
  `mean(record; dims = :draw)` with a `dose` on every field, failed with
  `duplicate field name`. A record whose own value contradicts its fields' is
  refused by name.

## 0.2.11

- **Breaking:** a reduction that pools trees no longer reports the first one's
  value for a fixed dim that differs between them. Averaging over subjects with
  `dose = 20` and `dose = 200` used to return a result, and a table, labelled
  `dose = 20`. That dim is now reduced, like `:subject` itself, and has no table
  column. A value that all pooled trees share is kept as before. If one part of
  a result pools differing values, the dim is reduced in all of it, so the parts
  still form one table. To keep a differing value, reduce within each group, or
  put it on an axis. Pooling trees that carry a fixed dim now infers as one of
  two result types; every other reduction infers as before.

## 0.2.10

- A table row now always carries the coordinates of the sibling it came from.
  Same-shaped siblings that differ only in a fixed dim (subjects on one time
  grid, each with its own `dose`), and record siblings with their own labels,
  used to melt under the first sibling's values. Each dim is checked on its
  own, so the dims siblings share stay constant-storage columns.
- `TreeTable(x; wide=…)` refuses, by name, to put values recorded at different
  coordinates into one row: widening `:subject` when each subject has its own
  times used to file every value under the first subject's times. Melt long,
  or make one table per level.
- `wide=` accepts a labelled axis that all siblings share even when another
  axis differs between them (`wide=:band` with per-subject times), and an axis
  shared by a record's fields when those are different kinds of reduction (a
  mean beside named quantiles, observations beside a mean).
- A record holding a wrapped scalar beside a plain one melts in either order.
- Reading a column of a record whose fields have different types no longer
  allocates per element.
- A sweep (`map` or `stack` over `TreeDim`s) treats any fixed value as one
  position, as it already did for numbers. A fixed string was swept character
  by character, and a fixed symbol threw. Sweeping a reduced dim is refused by
  name.
- Broadcasting pairs trees by position when their backing arrays start at
  different indices, so `X .- mean(X; dims)` works on shifted axes.
- Reducing an already fully reduced tree over the same dim returns it
  unchanged, whether its value is stored as an array or a scalar.
- `@kernel` works when it is the only name imported from TreeArrays.

## 0.2.9

- `TreeActualArray` rejects record fields whose live coordinates disagree,
  including reordered labels and nested fields. Align fields before viewing
  them together. Field-wise reductions retain the named field axis.
- A reduction now reports a field missing any requested dimension, even
  when the field carries other requested dimensions.
- Ragged reductions match labels without rounding mixed numeric coordinates.
  Union and intersection track only contributing positions, including when
  reducing several outer axes together.
- Reductions preserve shifted axes. Numeric views and `selectdim` pair
  one-based positions with the corresponding backing indices.
- Thinning chains to a single draw with `align=:thin_min` keeps each
  chain's first draw.

## 0.2.8

- Reductions now reject a record's field axis in `dims` and name it in the error.
  For a record with fields along `:stat`, `mean(r; dims=(:stat, :draw))` used to
  silently reduce only `:draw`. Use `mean(r; dims=:draw)` for a mean per field.

## 0.2.7

- A record whose fields are separate reductions melts wide whatever the field order: a record-valued field (`quantile(X, (q05 = …, …); dims)`, `hdi`) after a scalar field now flattens to prefixed columns (`q_q05`, `hdi_lower`), as it already did when it came first, instead of advertising one column whose read threw `BoundsError`.
- A record whose fields carry different coordinates (other labels, the same labels in another order, or a ragged field whose later subject differs) now refuses to melt by name. It used to melt silently under the first field's labels.

## 0.2.6

- Match labels when gathering tuple-backed axes, including union/intersection alignment and unequal axis lengths. Conformable tuple results retain their tuple backing.
- Choose sorting scratch from each independent slice's element type, so unrelated floating-point fields cannot round integer quantiles or HDI endpoints.

## 0.2.5

- Reject mismatched sibling dimensions or record fields before outer pooling.
- Preserve retained kernel slices when pooled scratch storage is reused, and preserve wider numeric types in later record fields.
- Read lazy record leaves once per gather and keep pooled slice dimensions in the callable type.
- Forward the documented `threads` and `align` options through `@kernel` tree methods.
- Reject mixed labelled/unlabelled axes in aligned numeric views in either sibling order.
- Support FlexiChains 0.7 and refresh maintained documentation and application dependencies.

## 0.2.4

- Compatibility: support NaNStatistics 1 alongside 0.6, retaining Julia 1.10
  support and the existing labelled, NaN-aware quantile reduction behavior.
  The test environment now exercises NaNStatistics 1.

## 0.2.3

- New: `TreeData(A::AbstractDimArray; axes = nothing, fixed_dims...)` through a
  DimensionalData weak-dependency extension. A's dims become named axes with
  their lookups as labels; the iteration dim `:iter` becomes `:draw`. Number
  cells stay a zero-copy leaf. One NamedTuple or array per cell, such as a model's
  return values from `returned(model, chain)`, is converted once into records,
  dense leaves and ragged nodes (arrays of arrays, e.g. participants with
  different numbers of trials). `axes` names the inner axes, mirroring the
  value's structure. A plain array of NamedTuples is still refused; the message
  now points to this route.
- New: `size(X, name)` and `axes(X, name)` read an axis length by dim name, on
  every tree shape.
- Changed: broadcasting over a tree (`exp.(X)`, `X .- 1`,
  `X .- mean(X; dims = :draw)`) now returns a tree with the same dims instead of
  a plain `Array` that dropped every label. Trees combine when their axes match
  by name, order and labels; a reduced or fixed dim stretches along the other
  tree's axis; records go field by field, ragged trees leaf by leaf. A plain
  array combined with a tree, and mismatched axes, refuse by name. Code that
  needs the plain array writes `parent(X) .- 1`. The old result was undocumented
  (a side effect of the forwarded array interface), and a scan of every known
  dependant found none relying on it.

## 0.2.2

- New keyword `align = nothing | :union | :intersect` on `mapslices` and every
  built-in reducer (`mean`, `sum`, `var`, `std`, `quantile`, `hdi`,
  `nanquantile`). It says how a reduction over a ragged tree's outer axis handles
  a **kept** axis whose labels differ between the leaves, for example
  participants with different numbers of trials. `:union` pools, at every label
  any leaf carries, the leaves that carry it; `:intersect` keeps only the labels
  every leaf carries. Labels are matched by value, never by position. The
  default still refuses by name, and the message now names `align`.
- Fix: reducing a ragged tree's outer axis **alone** (`dims = :subject`) checked
  only that the leaves had the same size. Leaves with the same size but
  different labels (subject 1 sampled at `t = 1.0`, subject 2 at `t = 1.5`) were
  pooled position by position under the first leaf's labels, with no error. That
  now refuses by name, unless `align` is given. The pooled reduction
  (`dims = (:draw, :subject)`) already checked labels.
- Fix: reducing a ragged tree's outer axis whose leaves are records with array
  fields gathered the whole field arrays instead of their elements. `mean`, `sum`
  and `std` happened to work on whole arrays; `quantile`, `hdi` and custom
  kernels such as `maximum` threw. Such fields are now reduced position by
  position.

## 0.2.1

- `TreeActualArray` now exposes numeric scalar-backed leaves, including fully
  reduced results, as zero-dimensional, read-only array views. `A[]` reads the
  stored scalar without copying; `parent(A)` retains the tree and `dims(A)`
  preserves fixed and reduced dimensions. `collect(A)` and `Array(A)` produce
  independent zero-dimensional arrays. Scalar leaves claiming real axes fail
  descriptively instead of silently dropping those axes.

## 0.2.0

This release removes unsupported construction forms. Kernels returning plain
`NamedTuple` records must return `TreeData(:interval => result)` instead.

- **Breaking:** `setdim` is removed. It was an exported stub that errored on
  every call since `bfc1de6`. A lazy re-label / fix-a-dim operation can be
  added later without a breaking change; `selectdim` restricts an axis today.
- **Breaking:** `TreeData(:time)` with dim names and no backing array now
  throws by name. It used to return a builder closure meant for
  `map(TreeData(:time), values, times)`, a constructor call that silently gave
  back a non-tree. Write the closure out:
  `map((v, t) -> TreeData(v, :time => t), values, times)`.
- **Breaking:** an `AbstractArray{<:NamedTuple}` backing (an array of structs),
  or a `Tuple` of `NamedTuple`s, is refused by name at construction. It matched none of the four leaf shapes
  and failed late inside a reduction (`float(::Type{Any})`). Records are stored
  struct-of-arrays: build `TreeData(:field => (; a = …, b = …), dims...)`, or
  wrap each element in its own record leaf,
  `TreeData(map(nt -> TreeData(:field => nt), x), dims...)`.
- **Breaking:** the same refusal applies where TreeArrays itself would have
  built that shape: a `mapslices` kernel, or a `map` / `stack` sweep cell, that
  returns a plain `NamedTuple` now throws by name instead of gathering into an
  array of structs that the next reduction could not read. Return
  `TreeData(:stat => nt)` (a named record leaf, as `quantile(X, p::NamedTuple)`
  and `hdi` do) or a scalar. `@kernel` already wraps its record and is unchanged.
- `src/setdim.jl` is renamed `src/sweeps.jl`; it holds only the `map` /
  `stack` scenario sweeps, which are otherwise unchanged.

## 0.1.2

- The public API is now listed on the documentation's API page under "Public
  API (frozen for 1.0)", and a test (`test/public_api.jl`) holds the export
  list to exactly that list. Anything not listed there is internal and may
  change without notice; that includes `TreeArrays.meta`, `TreeArrays.name`
  and the layout of a tree's `meta` NamedTuple.
- `quantile!` is no longer exported. TreeArrays never defined a method for it;
  the export only re-exported `Statistics.quantile!`, and no dependant used it
  through TreeArrays. A caller that did adds `using Statistics: quantile!`.
- The undocumented `Base.cat(X::TreeData...)` method is removed. It wrapped its
  arguments in a dimension-less `TreeTuple`; nothing used it. Build a positional
  container with `TreeData((X, Y), :name => (…, …))`, or a sweep with
  `map(f, TreeDim(...))`.
- Three corners of the surface are being decided before 1.0 and are marked as
  such on the API page: the exported `setdim` stub, the `TreeData(:time)`
  currying builder, and whether an array-of-structs backing is refused by name.

## 0.1.1

- A reduction with a scalar probability, such as
  `quantile(X, TreeDim(:median, 0.5); dims=:draw)`, can now be reduced again
  with `nanquantile`. Each position of that result holds a scalar, and the
  chained `nanquantile(result, TreeDim(:median2, 0.5); dims=:param)` used to
  throw `MethodError: no method matching float(::Type{Any})`; it now returns
  the median of medians. A chained `quantile` already worked, and now also
  sorts in a buffer of the data's own element type instead of an `Any` buffer
  (`c4cfcbb`).

## 0.1.0

The version every commit up to `3dfeb9f` carried. Its changes are not listed
here; the [documentation](https://nsiccha.github.io/TreeArrays.jl/dev/) describes
what it does.
