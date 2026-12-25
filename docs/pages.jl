# The navigation, for `makedocs` in make.jl and for the check in lint.jl.
pages = [
    "Start" => ["TreeArrays" => "index.md"],
    "Guides" => [
        "Named axes and records" => "getting-started.md",
        "Reductions" => "reductions.md",
        "Ragged data" => "ragged.md",
        "Streaming and caches" => "streaming.md",
        "Interoperability" => "tables.md",
    ],
    "Examples" => ["Concentration trajectories" => "trajectories.md"],
    "Reference" => ["API" => "api.md"],
]
