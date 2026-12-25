using Documenter, DocumenterVitepress

using TreeArrays
using AlgebraOfVega: write_vitepress_head
using DocsFits: vitepress_theme_install

include("lint.jl")  # also defines `pages`

# Figures: DocsFits' script draws them, and AlgebraOfVega supplies what it loads.
# Both write into `src`, where Git ignores them. The site serves every script itself.
let site = joinpath(@__DIR__, "src", ".vitepress")
    vitepress_theme_install(joinpath(site, "theme"))
    write_vitepress_head(joinpath(site, "vega-head.mts"), joinpath(@__DIR__, "src", "public"); source=:vendor)
end

makedocs(;
    modules  = [TreeArrays],
    authors  = "Nikolas Siccha",
    repo     = "https://github.com/nsiccha/TreeArrays.jl",
    sitename = "TreeArrays.jl",
    format = DocumenterVitepress.MarkdownVitepress(
        repo      = "github.com/nsiccha/TreeArrays.jl",
        devurl    = "dev",
        devbranch = "main",
        build_vitepress = false,
    ),
    pages,
    checkdocs = :exports,
    warnonly  = false,
)

DocumenterVitepress.build_docs(joinpath(@__DIR__, "build"))

# Root redirect: /TreeArrays.jl/ -> /TreeArrays.jl/dev/
let redirect = joinpath(@__DIR__, "build", "index.html")
    isfile(redirect) || write(redirect, """
    <!DOCTYPE html>
    <html><head><meta http-equiv="refresh" content="0; url=dev/"></head>
    <body>Redirecting to <a href="dev/">dev</a>...</body></html>
    """)
end

DocumenterVitepress.deploydocs(;
    repo         = "github.com/nsiccha/TreeArrays.jl",
    devbranch    = "main",
    push_preview = true,
)
