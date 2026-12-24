# Package scope

TreeArrays represents arrays and records with named dimensions. It supports
selection, reductions, and table or numeric-array views over rectangular and
ragged inputs. Arithmetic evaluates on the supplied leaves; the tree records
their structure and coordinates.

The [documentation](https://nsiccha.github.io/TreeArrays.jl/dev/) describes the
current API. Start with [named axes and records](docs/src/getting-started.md),
then [ragged inputs](docs/src/ragged.md) and [reductions](docs/src/reductions.md).
The [reference](docs/src/api.md) is generated from the current source.

## Benchmarks

Reduction benchmarks are described in [benchmark/README.md](benchmark/README.md).
No generated timings, plots, environment manifests, or sample arrays belong in git.
