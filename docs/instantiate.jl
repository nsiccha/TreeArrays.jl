# Instantiate reviewed dependency pins. Refresh them with pin-deps.sh, not on build.
using Pkg
VERSION >= v"1.12" || error("Documentation setup needs Julia 1.12 or newer for [sources] support.")
Pkg.activate(@__DIR__)
Pkg.instantiate()
