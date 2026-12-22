module TreeArraysNaNStatisticsExt

using TreeArrays
using TreeArrays: _eltype, _mapquantile, _QuantileLevels
using NaNStatistics: NaNStatistics
using Statistics: quantile!

# NaN-aware quantile on TreeData (todo b1am3w): drop NaNs from each slice
# before quantile!-ing it, so a NaN-containing posterior draw never throws
# (motivated by AoV `lineribbon` raising ArgumentError on NaN). Lives here,
# under NaNStatistics' own name, per user direction -- not a bespoke kwarg on
# Statistics.quantile. The level spellings, the result leaves, the reused scratch
# and the `threads = true` default are TreeArrays' own (`_mapquantile`).
#
# All-NaN slice returns NaN at every quantile level, matching NaNStatistics'
# own convention (nanquantile(all-NaN, q) === NaN, verified against
# NaNStatistics.jl's `_nanquantile!` source).
NaNStatistics.nanquantile(X::TreeData, levels::_QuantileLevels; dims, threads::Bool=true, align=nothing) =
    _mapquantile(_NaNQuantile{promote_type(float(_eltype(X)), Float64)}(), X, levels; dims, threads, align)

# The NaN type `T` is a type parameter, so the all-NaN branch stays concretely inferred: a
# captured runtime type reintroduces per-slice allocation (verified). `s` is the kernel's own
# scratch, already filled with the slice (`_ScratchKernel`), so it may be compacted and shrunk
# in place -- the next slice re-fills it at full length.
struct _NaNQuantile{T} end
function (::_NaNQuantile{T})(s::AbstractVector, p) where T
    n = _compactnan!(s)
    resize!(s, n)
    n == 0 ? _nanlike(p, T) : quantile!(s, p)
end

# in-place stable partition: move non-NaN values to the front of `v`, return
# their count. `isnan` is generic on `Real` (always false for non-floats), so
# this is a safe no-op walk for integer-eltype data.
function _compactnan!(v::AbstractVector)
    n = 0
    for i in eachindex(v)
        isnan(v[i]) || (n += 1; v[n] = v[i])
    end
    n
end

_nanlike(p::Number, ::Type{T}) where T = T(NaN)
_nanlike(p::Tuple, ::Type{T}) where T = ntuple(_ -> T(NaN), Val(length(p)))
_nanlike(p::AbstractArray, ::Type{T}) where T = fill(T(NaN), size(p))

end # module
