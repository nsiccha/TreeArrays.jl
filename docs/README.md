# Documentation

The navigation has four groups, in this order. Each page has one purpose:

| Group | Page | Purpose |
| --- | --- | --- |
| Start | `index.md` | Install TreeArrays and reduce a labelled array. |
| Guides | `getting-started.md` | Construct, select, and broadcast over named axes and records. |
| Guides | `reductions.md` | Reduce named dimensions and choose a summary's output structure. |
| Guides | `ragged.md` | Reduce irregular grids and choose coordinate alignment. |
| Guides | `streaming.md` | Retain per-draw statistics and reopen a mapped cache. |
| Guides | `tables.md` | Choose a table or array view and convert external containers. |
| Examples | `trajectories.md` | Summarize and plot simulated trajectories on irregular grids. |
| Reference | `api.md` | Look up public types, operations, and their restrictions. |

Runnable Julia blocks execute during `julia --project=docs docs/make.jl`.
On a fresh checkout, use Julia 1.12 or newer, run `npm install` inside
`docs/` (the VitePress build is explicit and does not install it), and run
`julia --project=docs docs/instantiate.jl`. This installs the versions pinned
in `docs/Manifest.toml`. Managed fleet builds use the canonical
`kb-docs-build` helper, which also supports the host's Julia 1.10 environment.
The build fails on documentation errors and checks exported docstrings.
Generated files belong in `docs/build/` or the paths in `docs/.gitignore`,
never in git.

Three parts are shared with our other documentation sites:

- The lint and the script that draws figures come from DocsFits, at the commit
  that `Project.toml` pins. `julia docs/lint.jl` checks the navigation, prose,
  code blocks, docstrings and example structure. It fetches the lint with Git
  and needs no installed package.
- AlgebraOfVega writes the figure scripts into `docs/src/public/aov/`, so the
  site loads nothing from another server.
- DocumenterVitepress supplies the default Vue components, Markdown plugins and
  theme files at build time. Keep only TreeArrays-specific overrides in
  `docs/src/.vitepress/`.

The example uses synthetic draws, not a fitted model. Its Reproduce footer
records the Julia/package versions and a source digest from the build. No fit
or benchmark runs in CI. The former `comparisons.md` essay and unbuilt
`pkpd_demo.jl` are removed; the supported bridges live in `tables.md`.
