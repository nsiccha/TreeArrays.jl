# Both benchmarks reduce the same draw × subject × time array to time × band.
using Printf, TreeArrays
using LinearAlgebra: BLAS
import Statistics
import Tables

# Keep BLAS parallelism independent of the Julia thread count under test.
BLAS.set_num_threads(1)

const N_DRAW = 1000
const N_SUBJ = 179
const N_TIME = 50
const WIDEP = (q025 = 0.025, q10 = 0.1, q25 = 0.25, q50 = 0.5, q75 = 0.75, q90 = 0.9, q975 = 0.975)
const BANDS = values(WIDEP)
const BANDSV = collect(BANDS)

gen_draws() = randn(N_DRAW, N_SUBJ, N_TIME)

# Only the disposable draw × time means are reordered by quantile!.
function ribbon!(means)
    out = Matrix{Float64}(undef, size(means, 2), length(BANDS))
    for t in axes(means, 2)
        Statistics.quantile!(@view(out[t, :]), @view(means[:, t]), BANDSV)
    end
    out
end

pipeline_array(x) = ribbon!(dropdims(Statistics.mean(x; dims = 2); dims = 2))

function ta_summary(x, bands)
    X = TreeData(x, :draw, :subject, :time => axes(x, 3))
    quantile(mean(X; dims = :subject), bands; dims = :draw)
end

fmt_time(t) = t < 1e-6 ? @sprintf("%.1f ns", t*1e9) :
              t < 1e-3 ? @sprintf("%.1f μs", t*1e6) :
              t < 1.0  ? @sprintf("%.2f ms", t*1e3) : @sprintf("%.2f s", t)
fmt_bytes(b) = b < 1024 ? "$(b) B" :
               b < 1024^2 ? @sprintf("%.1f KiB", b/1024) : @sprintf("%.2f MiB", b/1024^2)
