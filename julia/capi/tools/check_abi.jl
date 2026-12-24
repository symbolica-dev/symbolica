#!/usr/bin/env julia
# Verify symbol parity between the compiled cdylib exports, C header declarations, Julia's
# `CAPI_FUNCTIONS` table and the `CAPI_SYMBOLS` table that host crates link against.

using Libdl

function extract_cdylib_exports(lib_path::AbstractString)
    syms = Set{String}()
    out = read(`nm -D --defined-only $lib_path`, String)
    for line in eachline(IOBuffer(out))
        parts = split(line)
        length(parts) >= 3 || continue
        parts[2] == "T" || continue
        name = parts[3]
        startswith(name, "sym_") && push!(syms, name)
    end
    syms
end

function extract_header_decls(header_path::AbstractString)
    src = read(header_path, String)
    cleaned = replace(src, r"/\*.*?\*/"s => "")
    syms = Set{String}()
    for m in eachmatch(r"\b(sym_[a-zA-Z0-9_]+)\s*\(", cleaned)
        push!(syms, m.captures[1])
    end
    syms
end

function extract_julia_capi(capi_jl_path::AbstractString)
    src = read(capi_jl_path, String)
    m = match(r"const\s+CAPI_FUNCTIONS\s*=\s*\((.*?)\n\)"s, src)
    m === nothing && error("could not locate CAPI_FUNCTIONS in $capi_jl_path")
    syms = Set{String}()
    for sm in eachmatch(r":(sym_[a-zA-Z0-9_]+)", m.captures[1])
        push!(syms, sm.captures[1])
    end
    syms
end

# The `CAPI_SYMBOLS` table of `rust/src/lib.rs`, which keeps all functions linked in host crates.
function extract_rust_symbol_table(lib_rs_path::AbstractString)
    src = read(lib_rs_path, String)
    m = match(r"\ncapi_symbols!\s*\{(.*?)\n\}"s, src)
    m === nothing && error("could not locate the capi_symbols! table in $lib_rs_path")
    names = [sm.captures[1] for sm in eachmatch(r"\b(sym_[a-zA-Z0-9_]+)\b", m.captures[1])]
    allunique(names) || error("duplicate entries in the capi_symbols! table of $lib_rs_path")
    Set{String}(names)
end

function find_cdylib(capi_root::AbstractString)
    haskey(ENV, "SYMBOLICA_CAPI_LIB") && return ENV["SYMBOLICA_CAPI_LIB"]
    name = (Sys.iswindows() ? "" : "lib") * "symbolica_capi." * Libdl.dlext
    for profile in ("release", "debug")
        p = joinpath(capi_root, "rust", "target", profile, name)
        isfile(p) && return p
    end
    return nothing
end

function check_abi(capi_root::AbstractString)
    hdr = extract_header_decls(joinpath(capi_root, "rust", "include", "symbolica_capi.h"))
    jl = extract_julia_capi(joinpath(capi_root, "SymbolicaCAPI", "src", "capi.jl"))

    comparisons = Tuple{String, Set{String}, String, Set{String}}[
        ("header vs capi.jl", hdr, "capi.jl", jl),
        ("header vs CAPI_SYMBOLS", hdr, "CAPI_SYMBOLS",
            extract_rust_symbol_table(joinpath(capi_root, "rust", "src", "lib.rs"))),
    ]
    lib = find_cdylib(capi_root)
    if lib !== nothing && Sys.which("nm") !== nothing
        so = extract_cdylib_exports(lib)
        push!(comparisons, ("cdylib vs header", so, "header", hdr))
        push!(comparisons, ("cdylib vs capi.jl", so, "capi.jl", jl))
    end

    ok = true
    for (label, a, other, b) in comparisons
        only_a = sort!(collect(setdiff(a, b)))
        only_b = sort!(collect(setdiff(b, a)))
        if !isempty(only_a) || !isempty(only_b)
            ok = false
            println("ABI mismatch ($label):")
            isempty(only_a) || println("  missing from $other: ", join(only_a, ", "))
            isempty(only_b) || println("  extra in $other:     ", join(only_b, ", "))
        end
    end
    ok || error("C ABI 3-way check failed")
    println("C ABI parity verified: $(length(hdr)) symbols in sync across $(lib === nothing ? "header, CAPI_SYMBOLS and Julia" : "cdylib, header, CAPI_SYMBOLS and Julia").")
    return length(hdr)
end

if abspath(PROGRAM_FILE) == @__FILE__
    check_abi(normpath(joinpath(@__DIR__, "..")))
end
