# Measure the time to turn a materialized summary into a Vega-Lite spec or
# a drawn Makie figure. Separately time the full TreeArrays reduction from
# raw draws through the Vega-Lite spec.
#
# Run:  julia --project=benchmark/plot benchmark/plot/plot_benchmarks.jl

using AlgebraOfVega                      # data, mapping, visual, Band, Lines, lineribbon, to_vegalite
using AlgebraOfGraphics: draw            # AoG render entry point (draws AoV specs via AoV's Makie ext)
import CairoMakie                        # headless Cairo backend; imported, not `using`: it also
                                         # exports Band/Lines, which would clash with AoV's
using Chairmarks
include("../common.jl")

# The ordered probabilities pair from the outside in around the median.
const BANDNAMES = keys(WIDEP)
const MEDIAN = BANDNAMES[only(findall(==(0.5), BANDS))]
const RIBBONS = [BANDNAMES[i] => BANDNAMES[end+1-i] for i in 1:length(BANDS)÷2]

# Materialize the reference summary once outside the timed plot builds.
function reduced_summary_nt(x)
    q = pipeline_array(x)
    merge((time = collect(axes(x, 3)),),
          NamedTuple{BANDNAMES}(ntuple(i -> q[:, i], length(BANDNAMES))))
end
const SUMMARY = reduced_summary_nt(gen_draws())

# --- AoV: reduced wide table -> Vega-Lite spec dict ---------------------------
plot_aov(nt) = to_vegalite(data(nt) * mapping(:time, MEDIAN) * lineribbon(bands = RIBBONS))

# --- AoG: reduced wide table -> drawn Makie figure (CairoMakie) ---------------
# AoG has no `lineribbon`; compose nested Bands + a median Lines layer.
function plot_aog(nt)
    bands = mapreduce(+, enumerate(RIBBONS)) do (i, (lo, hi))
        data(nt) * mapping(:time, lo, hi) * visual(Band; alpha = (i + 1) / 10)
    end
    draw(bands + data(nt) * mapping(:time, MEDIAN) * visual(Lines))
end

# Named quantiles supply the wide columns that lineribbon consumes directly.
ta_native_aov(x) = plot_aov(ta_summary(x, WIDEP))

# Output-equivalence: TA's native wide-emit must match a base-Julia type-7 ref
# (row-aligned by the melted :time column, so ordering-agnostic).
function ta_native_maxabsdiff(x)
    ref = pipeline_array(x)
    rows = Tables.rows(ta_summary(x, WIDEP))
    maximum(abs(getproperty(row, nm) - ref[Int(row.time), i])
            for row in rows for (i, nm) in enumerate(BANDNAMES))
end

row(name, s) = @printf("%-30s %12s %12d %14s\n", name, fmt_time(s.time), s.allocs, fmt_bytes(s.bytes))

function main()
    # sanity: every path produces a plot object
    println("AoV spec:   ", typeof(plot_aov(SUMMARY)))
    println("AoG figure: ", typeof(plot_aog(SUMMARY)))
    println("TA-native AoV spec: ", typeof(ta_native_aov(gen_draws())))

    Δ = ta_native_maxabsdiff(gen_draws())
    @printf("\nTA-native wide-emit output-equivalence vs base-Julia type-7: max |Δ| = %.2e  %s\n",
            Δ, Δ == 0 ? "✓ EXACT" : Δ < 1e-10 ? "✓" : "✗ MISMATCH")

    println("\n(A) plot-build from a materialized ribbon ($N_TIME x $(length(BANDSV)) bands)  (@be, min)\n")
    @printf("%-30s %12s %12s %14s\n", "plot layer", "time", "allocs", "bytes")
    row("AoV (to_vegalite spec)", minimum(@be SUMMARY plot_aov))
    row("AoG (Makie draw)",       minimum(@be SUMMARY plot_aog))

    println("\n(B) TA-native draws→AoV  (mean:subject → 1-pass wide-record ribbon:draw → spec, NO pivot)  (@be, min)\n")
    @printf("%-30s %12s %12s %14s\n", "cell", "time", "allocs", "bytes")
    row("TreeArrays → AoV (native)", minimum(@be gen_draws() ta_native_aov))
end

main()
