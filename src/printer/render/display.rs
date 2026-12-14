use super::*;

pub(super) static DEFAULT: LazyLock<RenderOptions> = LazyLock::new(RenderOptions::for_display);

/// Format a value directly in `println!`, `write!` or `format!`.
/// For a custom callback or a fallible printer, use [`Render`].
pub trait RenderExt: for<'r> Printable<RenderSession<'r>> + Sized {
    /// Use terminal-aware text, select a preset such as [`Rendered::latex`],
    /// or supply your own settings with [`Rendered::with`].
    fn render(&self) -> Rendered<'_, Self> {
        Rendered {
            value: self,
            options: &DEFAULT,
            initial: Frame::ROOT,
        }
    }
}

impl<T: for<'r> Printable<RenderSession<'r>>> RenderExt for T {}

/// A value ready to display. Formatting starts when you write it to a destination.
///
/// Create this with [`RenderExt::render`]. Each preset and [`Self::with`]
/// replaces all previous settings, so the last choice wins.
#[must_use]
pub struct Rendered<'a, T> {
    value: &'a T,
    options: &'a RenderOptions,
    initial: Frame,
}

macro_rules! presets {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {
        $(
            $(#[$doc])*
            pub fn $name(self) -> Self {
                static OPTIONS: LazyLock<RenderOptions> = LazyLock::new(RenderOptions::$name);
                self.with(&OPTIONS)
            }
        )*
    };
}

impl<'a, T> Rendered<'a, T> {
    /// Borrow settings for this value. To customize a preset, start with
    /// the corresponding [`RenderOptions`] constructor.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    ///
    /// let x = parse!("x^2");
    /// let opts = RenderOptions::new().num_exp_as_superscript(true);
    /// assert_eq!(x.render().with(&opts).to_string(), "x²");
    /// assert_eq!(x.render().with(&opts).latex().to_string(), "x^{2}");
    /// ```
    pub fn with(self, options: &'a RenderOptions) -> Self {
        Self { options, ..self }
    }

    /// Set the position of this value in a larger formula.
    ///
    /// # Examples
    /// ```
    /// use symbolica::prelude::*;
    /// let x = parse!("x+y");
    /// assert_eq!(x.render().in_role(PrintRole::PowerBase).to_string(), "(x+y)");
    /// ```
    pub fn in_role(self, role: PrintRole) -> Self {
        Self {
            initial: self.initial.in_role(role),
            ..self
        }
    }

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
        let mut frame = self.initial.clone();
        frame.position.signed = f.sign_plus();
        render
            .write_in(self.value, f, frame)
            .map(|_| ())
            .map_err(|_| fmt::Error)
    }
}
