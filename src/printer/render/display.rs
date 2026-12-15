use super::*;

pub(super) static DEFAULT: LazyLock<RenderOptions> = LazyLock::new(RenderOptions::for_display);

/// Format a value directly in `println!`, `write!` or `format!`.
/// For a custom callback or a fallible printer, use [`Render`].
pub trait RenderExt: for<'r> Printable<RenderSession<'r>> + Sized {
    /// Use terminal-aware text. Select another format with e.g. [`Rendered::latex`].
    fn render(&self) -> Rendered<'_, Self> {
        self.render_with(&DEFAULT)
    }

    /// Borrow the options for this display. The same settings can be used for other values.
    fn render_with<'a>(&'a self, options: &'a RenderOptions) -> Rendered<'a, Self> {
        Rendered {
            value: self,
            options,
        }
    }
}

impl<T: for<'r> Printable<RenderSession<'r>>> RenderExt for T {}

/// A value ready to display. Formatting starts when you write it to a destination.
///
/// Create this with [`RenderExt::render`] or [`RenderExt::render_with`].
/// Selecting a preset replaces all current settings. To adjust a preset,
/// use e.g. `expr.render_with(&RenderOptions::latex().precision(5))`.
#[must_use]
pub struct Rendered<'a, T> {
    value: &'a T,
    options: &'a RenderOptions,
}

macro_rules! presets {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {
        $(
            $(#[$doc])*
            pub fn $name(self) -> Self {
                static OPTIONS: LazyLock<RenderOptions> = LazyLock::new(RenderOptions::$name);
                Self { options: &OPTIONS, ..self }
            }
        )*
    };
}

impl<T> Rendered<'_, T> {
    presets! {
        /// Format for LaTeX math mode.
        latex,
        /// Format for Typst math mode.
        typst,
        /// Preview as a MathML fragment. For a complete `<math>` element use [`Render::mathml`].
        mathml,
        /// Use Symbolica notation with namespaces and lossless floating-point literals.
        file,
        /// Use Symbolica file notation with short symbol names.
        file_no_namespace,
        /// Use Mathematica syntax.
        mathematica,
        /// Use SymPy syntax.
        sympy,
    }
}

impl<T: RenderExt> fmt::Display for Rendered<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut render = Render::borrowed(self.options);
        if let Some(precision) = f.precision() {
            render.options.to_mut().numbers.precision = Some(precision);
        }
        if f.alternate() {
            render.options.to_mut().namespaces.hide_all_namespaces = false;
        }
        if let Some(width) = f.width() {
            render.options.to_mut().layout.max_line_length = Some(width);
        }
        if let Some(align) = f.align() {
            render.options.to_mut().layout.terms_on_new_line = align == fmt::Alignment::Right;
        }
        let state = PrintState::from_fmt(f);
        let frame = Frame::nested(state, Parent::native(state));
        render
            .write_in(self.value, f, frame)
            .map(|_| ())
            .map_err(|_| fmt::Error)
    }
}
