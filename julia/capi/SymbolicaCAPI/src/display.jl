# Interactive MathML paged expression viewer (backed by Symbolica's shared `paging.js`).

"""
    MathMLViewer(x; page_size = 25, font_size = nothing)
    paged(x; page_size = 25, font_size = nothing)

Interactive paged MathML viewer for an `Expression`, `Sym`, or `Polynomial`.

In Pluto.jl, `MathMLViewer` mounts Symbolica's native `paging.js` interface over Pluto's
built-in JS link (supporting pagination, page size selection, clickable `[n]` omission
expansion, hover previews, pinned popups, and zoom) with zero extra dependencies or ports.
Outside interactive notebooks, `MIME"text/html"` renders a static native MathML preview.
"""
mutable struct MathMLViewer
    @atomic ptr::Ptr{CViewer}
    const page_size::Int
    const font_size::Union{Nothing, Float64}

    function MathMLViewer(e::Symbolic; page_size::Integer = 25,
            font_size::Union{Nothing, Real} = nothing)
        e = Expression(e)
        fs = font_size === nothing ? 0.0 : Float64(font_size)
        out = Ref{Ptr{CViewer}}(C_NULL)
        @capi sym_viewer_from_atom(e::Ptr{CAtom}, page_size::Csize_t, fs::Float64,
            out::Ref{Ptr{CViewer}})
        finalizer(release!, new(out[], Int(page_size), font_size === nothing ? nothing : fs))
    end

    function MathMLViewer(p::Polynomial; page_size::Integer = 25,
            font_size::Union{Nothing, Real} = nothing)
        fs = font_size === nothing ? 0.0 : Float64(font_size)
        out = Ref{Ptr{CViewer}}(C_NULL)
        @capi sym_viewer_from_poly(p::Ptr{CPoly}, page_size::Csize_t, fs::Float64,
            out::Ref{Ptr{CViewer}})
        finalizer(release!, new(out[], Int(page_size), font_size === nothing ? nothing : fs))
    end
end

paged(x; page_size::Integer = 25, font_size::Union{Nothing, Real} = nothing) =
    MathMLViewer(x; page_size, font_size)

free_function(::Type{MathMLViewer}) = ptr_sym_viewer_free[]
Base.cconvert(::Type{Ptr{CViewer}}, v::MathMLViewer) = v
Base.unsafe_convert(::Type{Ptr{CViewer}}, v::MathMLViewer) = handle(v)

"Return the ES module source of Symbolica's shared MathML pager (`paging.js`)."
pager_javascript() = unsafe_string(ccall(ptr_sym_pager_javascript[], Cstring, ()))

"Whether the viewer's initial page fits completely without pagination or omitted subexpressions."
function is_compact(v::MathMLViewer)
    out = Ref{Cint}(0)
    @capi sym_viewer_is_compact(v::Ptr{CViewer}, out::Ref{Cint})
    out[] != 0
end

"Return the initial page payload as JSON for `paging.js`'s `mount({ el, page, send })`."
function initial_page_json(v::MathMLViewer)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi_long sym_viewer_initial_page(v::Ptr{CViewer}, out::Ref{Ptr{Cchar}})
    take_string(out)
end

"Handle a frontend pager JSON message and return the JSON response (`[field, payload]` or `null`)."
function handle_message_json(v::MathMLViewer, msg::AbstractString)
    msg = String(msg)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi_long sym_viewer_handle_message(
        v::Ptr{CViewer}, msg::Ptr{UInt8}, sizeof(msg)::Csize_t, out::Ref{Ptr{Cchar}})
    take_string(out)
end

"Render a static native MathML HTML preview of the current page."
function static_html(v::MathMLViewer)
    out = Ref{Ptr{Cchar}}(C_NULL)
    @capi_long sym_viewer_static_html(v::Ptr{CViewer}, out::Ref{Ptr{Cchar}})
    take_string(out)
end

Base.show(io::IO, v::MathMLViewer) =
    print(io, "MathMLViewer(page_size=", v.page_size, ")")

const STIX_FONT_STYLE = """<style id="symbolica-mathml-font">@font-face{font-family:"STIX Two Math";src:local("STIX Two Math"),url("https://cdn.jsdelivr.net/gh/stipub/stixfonts@2.13b171/fonts/static_otf_woff2/STIXTwoMath-Regular.woff2") format("woff2");font-display:swap}</style>"""

function show_interactive_pluto(io::IO, v::MathMLViewer, link_fn)
    initial_json = replace(initial_page_json(v), "</" => "<\\/")
    callback = msg -> begin
        if msg == "__symbolica_pager_js__"
            return pager_javascript()
        end
        (@atomic :monotonic v.ptr) == C_NULL && return "null"
        return handle_message_json(v, String(msg))
    end
    on_cancel = () -> finalize(v)

    write(io, "<div class=\"symbolica-mathml-viewer\" style=\"width:100%;min-width:0;\"></div><script>(async () => {\n")
    write(io, "  const el = currentScript.previousElementSibling;\n")
    write(io, "  const sendRaw = ")
    link_fn(io, callback, on_cancel)
    write(io, ";\n")
    write(io, "  const initialPage = ", initial_json, ";\n")
    write(io, """
      let invalidated = false;
      let handle = null;
      invalidation.then(() => {
        invalidated = true;
        try { handle?.close(); } catch (_) {}
      });
      try {
        if (!window.__symbolica_pager_mod) {
          window.__symbolica_pager_mod = sendRaw("__symbolica_pager_js__").then((src) => {
            const url = URL.createObjectURL(new Blob([src], { type: "text/javascript" }));
            return import(url);
          }).catch((err) => {
            window.__symbolica_pager_mod = null;
            throw err;
          });
        }
        const mod = await window.__symbolica_pager_mod;
        if (invalidated) return;
        handle = mod.mount({
          el,
          page: initialPage,
          send: async (msg) => {
            // Pluto owns the viewer lifecycle via `on_cancellation`, and `initialPage` is
            // already populated, so skip `attach` and `dispose` (which fires after Pluto
            // has already unregistered this cell's JS link).
            if (invalidated || msg.action === "attach" || msg.action === "dispose") return null;
            return JSON.parse(await sendRaw(JSON.stringify(msg)));
          },
        });
      } catch (err) {
        if (!invalidated) el.innerHTML = initialPage.html || String(err);
      }
    })();</script>""")
end

function Base.show(io::IO, ::MIME"text/html", v::MathMLViewer)
    link_fn = get(io, :pluto_with_js_link, nothing)
    if link_fn !== nothing
        show_interactive_pluto(io, v, link_fn)
    else
        write(io, STIX_FONT_STYLE, static_html(v))
    end
end

function show_symbolic_html(io::IO, m::MIME"text/html", x)
    v = MathMLViewer(x)
    link_fn = get(io, :pluto_with_js_link, nothing)
    if link_fn !== nothing && !is_compact(v)
        show_interactive_pluto(io, v, link_fn)
    else
        html = static_html(v)
        finalize(v)
        write(io, STIX_FONT_STYLE, html)
    end
end

Base.show(io::IO, m::MIME"text/html", e::Symbolic) = show_symbolic_html(io, m, e)
Base.show(io::IO, m::MIME"text/html", p::Polynomial) = show_symbolic_html(io, m, p)
