# Compare reductions for a population-mean time course with Chairmarks `@be`.
#
#   raw draws  [draw x subject x time]
#     -> mean over :subject   -> population-mean trajectory per (draw, time)
#     -> quantile over :draw   -> posterior ribbon bands per time
#   => a (time x band) summary  ->  lineribbon(x = time, bands = …)
#
# Backends
#   Array           - Statistics.mean and quantile! on dense arrays.
#   DataFrames      - the incumbent combine(groupby) (must MELT the 3D array into
#                     an n_draw*n_subj*n_time long frame first).
#   DimensionalData - named-dim storage + EAGER reduce.
#   FlexiChains     - a sampler-output container (draws-in-a-chain); a dense
#                     prediction tensor is an awkward fit (its own docs: array-
#                     valued params must be broken up) — included as a round-trip.
#   TreeArrays      - chained cross-axis reduction; labels stay axes, nothing melts.
#
# The plotting benchmark uses a separate environment. All backends use
# NaN-free synthetic data and type-7 quantiles.
#
# Run:  julia --project=benchmark benchmark/benchmarks.jl

using Chairmarks
import DataFrames as DF
import DimensionalData as DD
import FlexiChains as FC

include("common.jl")

# ---------------------------------------------------------------------------
# 1. DataFrames — the incumbent combine(groupby) (+ the melt it forces).
# ---------------------------------------------------------------------------
function pipeline_df(x)
    nd, ns, nt = size(x)
    df = DF.DataFrame(
        draw    = repeat(1:nd, outer = ns * nt),
        subject = repeat(1:ns, inner = nd, outer = nt),
        time    = repeat(1:nt, inner = nd * ns),
        value   = vec(x),
    )
    g1 = DF.combine(DF.groupby(df, [:draw, :time]), :value => Statistics.mean => :m)
    g2 = DF.combine(DF.groupby(g1, :time)) do s
        DF.DataFrame(band = BANDSV, val = Statistics.quantile(s.m, BANDSV))
    end
    g2
end

# ---------------------------------------------------------------------------
# 2. DimensionalData — named-dim storage + EAGER reduce (mean over :subject is
#    DD's sweet spot; the ribbon quantile has no lazy new-axis form so it drops
#    back to manual array work).
# ---------------------------------------------------------------------------
function pipeline_dd(x)
    nd, ns, nt = size(x)
    A = DD.DimArray(x, (DD.Dim{:draw}(1:nd), DD.Dim{:subject}(1:ns), DD.Dim{:time}(1:nt)))
    m = dropdims(Statistics.mean(A; dims = DD.Dim{:subject}); dims = DD.Dim{:subject})  # draw × time
    ribbon!(parent(m))
end

# ---------------------------------------------------------------------------
# 3. FlexiChains — draws held in a VNChain (one array-valued `pred` var), then
#    extracted + reduced. Represents "your draws arrived in a chains container".
# ---------------------------------------------------------------------------
function pipeline_flexi(x)
    nd, ns, nt = size(x)
    col = reshape([x[d, :, :] for d in 1:nd], nd, 1)       # (nd×1) of (ns×nt) matrices
    ch = FC.FlexiChain{FC.VarName}(nd, 1, Dict(FC.Parameter(FC.@varname(pred)) => col))
    dm = ch[FC.@varname(pred)]                              # DimMatrix (nd×1) of matrices
    m = Matrix{Float64}(undef, nd, nt)
    @inbounds for d in 1:nd
        pm = dm[d, 1]
        for t in 1:nt
            acc = 0.0
            for j in 1:ns
                acc += pm[j, t]
            end
            m[d, t] = acc / ns
        end
    end
    ribbon!(m)
end

# ---------------------------------------------------------------------------
# 4. TreeArrays — chained cross-axis reduction; nothing is stacked/melted.
# ---------------------------------------------------------------------------
pipeline_ta(x) = ta_summary(x, TreeDim(:band, BANDS))

# ---------------------------------------------------------------------------
# Correctness: reduce every stack's output to the same (TIME x BANDS) matrix.
# ---------------------------------------------------------------------------
function canon_table(result)
    cols = Tables.columns(result)
    valname = only(setdiff(collect(Tables.columnnames(cols)), (:time, :band)))
    # A missing (time, band) must fail the comparison with the finite reference.
    out = fill(NaN, maximum(cols.time), length(BANDS))
    for row in Tables.rows(result)
        out[Int(row.time), findfirst(≈(row.band), BANDSV)] = getproperty(row, valname)
    end
    out
end

const STACKS = [
    ("Array (floor)",   pipeline_array, identity),
    ("DataFrames",      pipeline_df,    canon_table),
    ("DimensionalData", pipeline_dd,    identity),
    ("FlexiChains",     pipeline_flexi, identity),
    ("TreeArrays",      pipeline_ta,    canon_table),
]

function check_equivalence()
    x = gen_draws()
    ref = pipeline_array(x)
    println("output-equivalence vs Array floor:")
    for (name, f, canon) in STACKS
        try
            m = canon(f(x))
            @printf("  %-16s %s (max |Δ| = %.2e)\n", name, m ≈ ref ? "✓" : "✗ MISMATCH",
                    maximum(abs, m .- ref))
        catch e
            @printf("  %-16s ⚠ errored: %s\n", name, sprint(showerror, e))
        end
    end
end

function run_benchmarks()
    println("\nscale: $N_DRAW draws x $N_SUBJ subjects x $N_TIME time  (@be, min sample)\n")
    @printf("%-16s %12s %12s %14s %9s\n", "stack", "time", "allocs", "bytes", "vs floor")
    base = nothing
    for (name, f, _) in STACKS
        try
            s = minimum(@be gen_draws() f)
            base === nothing && (base = s.time)
            @printf("%-16s %12s %12d %14s %8.1fx\n",
                    name, fmt_time(s.time), s.allocs, fmt_bytes(s.bytes), s.time / base)
        catch e
            @printf("%-16s  errored: %s\n", name, sprint(showerror, e))
        end
    end
end

check_equivalence()
run_benchmarks()
