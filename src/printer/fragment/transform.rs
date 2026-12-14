//! Customize how an argument appears inside a particular function.
use super::*;

type Transform = dyn Fn(PrintFragment) -> Result<PrintFragment, &'static str> + Send + Sync;

/// An edit to an argument's display template. Use [`PrintFragment::map_arg`]
/// to apply an edit such as adding a hat to the base of an indexed symbol.
#[derive(Clone)]
pub struct PrintTransform {
    transform: Arc<Transform>,
    key: Option<Arc<[u8]>>,
}

impl fmt::Debug for PrintTransform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PrintTransform(..)")
    }
}

impl PartialEq for PrintTransform {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.transform, &other.transform)
            || (self.key.is_some() && self.key == other.key)
    }
}

impl Eq for PrintTransform {}

impl PrintTransform {
    pub(crate) fn apply(
        &self,
        part: PrintFragment,
        atom: AtomView<'_>,
    ) -> Result<PrintFragment, &'static str> {
        let result = (self.transform)(part)?;
        result.validate_for(atom)?;
        Ok(result)
    }
}

impl PrintFragment {
    /// Edit the layout of argument `index` after its printer has chosen how
    /// to display it. Argument references in the result still refer to that
    /// child's arguments. If the child uses the default notation, the edit
    /// receives [`Self::Native`] and can wrap it like any other fragment.
    ///
    /// An invalid edit keeps the original layout unless strict printing is enabled.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    /// let p = symbol!("mapped::p", print = P::text("p").subscript(P::index(0)));
    /// let hat = symbol!("mapped::hat", print = P::map_arg(0, |p| p.map_base(P::hat)));
    /// assert_eq!(function!(hat, function!(p, 1)).to_string(), "hat(p)_(j)");
    /// ```
    pub fn map_arg(index: usize, transform: impl Fn(Self) -> Self + Send + Sync + 'static) -> Self {
        Self::try_map_arg(index, move |part| Ok(transform(part)))
    }

    /// Edit a child layout with a fallible function. On error the child keeps
    /// its usual layout unless strict printing is enabled.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let edit = P::try_map_arg(0, |child| match child {
    ///     P::Native => Err("expected a custom layout"),
    ///     part => Ok(part.map_base(P::hat)),
    /// });
    /// let unit = symbol!("print_demo::unit", print = edit);
    /// assert_eq!(function!(unit, 1).to_string(), "1");
    /// ```
    pub fn try_map_arg(
        index: usize,
        transform: impl Fn(Self) -> Result<Self, &'static str> + Send + Sync + 'static,
    ) -> Self {
        Self::map_arg_with_key(index, None, transform)
    }

    pub(crate) fn map_arg_with_key(
        index: usize,
        key: Option<Vec<u8>>,
        transform: impl Fn(Self) -> Result<Self, &'static str> + Send + Sync + 'static,
    ) -> Self {
        Self::MapArg(
            index,
            PrintTransform {
                transform: Arc::new(transform),
                key: key.map(Arc::from),
            },
        )
    }

    /// Edit the base beneath scripts, retaining the script columns, head
    /// coloring and precedence. Other layouts are treated as a single base.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let p = P::text("p").subscript(P::index(0));
    /// let f = symbol!("print_demo::map_base", print = p.map_base(P::hat));
    /// assert_eq!(function!(f, 0).to_string(), "hat(p)_(i)");
    /// ```
    pub fn map_base(self, transform: impl FnOnce(Self) -> Self) -> Self {
        self.try_map_base::<std::convert::Infallible>(|base| Ok(transform(base)))
            .unwrap()
    }

    pub(crate) fn try_map_base<E>(
        mut self,
        transform: impl FnOnce(Self) -> Result<Self, E>,
    ) -> Result<Self, E> {
        let mut base = &mut self;
        while let Self::Subscript(b, _)
        | Self::Superscript(b, _)
        | Self::Scripts(b, _, _)
        | Self::MultiScripts { base: b, .. }
        | Self::WithCustomRole(_, b)
        | Self::WithRole(_, b)
        | Self::WithPrecedence(_, b)
        | Self::Head(b) = base
        {
            base = b;
        }
        *base = transform(std::mem::replace(base, Self::Native))?;
        Ok(self)
    }

    /// Replace the base, preserving attached scripts.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let p = P::text("p").subscript(P::index(0));
    /// let f = symbol!("print_demo::with_base", print = p.with_base("q"));
    /// assert_eq!(function!(f, 0).to_string(), "q_(i)");
    /// ```
    pub fn with_base(self, base: impl Into<Self>) -> Self {
        self.map_base(|_| base.into())
    }

    /// Replace the lettering of a literal base. Leave opaque and composite bases intact.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let p = P::text("p").subscript(P::index(0));
    /// let f = symbol!("print_demo::with_style", print = p.with_style(MathStyle::Bold));
    /// assert_eq!(function!(f, 0).to_string(), "𝐩_(i)");
    /// ```
    pub fn with_style(self, style: MathStyle) -> Self {
        self.map_base(|base| match base {
            Self::Text(s) | Self::Styled(s, _) => Self::Styled(s, style),
            other => other,
        })
    }

    /// Set the lower script, retaining an existing upper script.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let t = P::text("T").scripts("i", "j");
    /// let f = symbol!("print_demo::with_subscript", print = t.with_subscript("k"));
    /// assert_eq!(f.to_atom().to_string(), "T_(k)^(j)");
    /// ```
    pub fn with_subscript(self, script: impl Into<Self>) -> Self {
        self.set_script(script.into(), true)
    }

    /// Set the upper script, retaining an existing lower script.
    ///
    /// # Examples
    ///
    /// ```
    /// use symbolica::prelude::*;
    /// use PrintFragment as P;
    ///
    /// let t = P::text("T").scripts("i", "j");
    /// let f = symbol!("print_demo::with_superscript", print = t.with_superscript("k"));
    /// assert_eq!(f.to_atom().to_string(), "T_(i)^(k)");
    /// ```
    pub fn with_superscript(self, script: impl Into<Self>) -> Self {
        self.set_script(script.into(), false)
    }

    fn set_script(self, script: Self, lower: bool) -> Self {
        use PrintFragment::*;
        let script = Box::new(script);
        match (self, lower) {
            (Head(body), _) => Head(Box::new(body.set_script(*script, lower))),
            (WithCustomRole(role, body), _) => {
                WithCustomRole(role, Box::new(body.set_script(*script, lower)))
            }
            (WithRole(role, body), _) => WithRole(role, Box::new(body.set_script(*script, lower))),
            (WithPrecedence(p, body), _) => {
                WithPrecedence(p, Box::new(body.set_script(*script, lower)))
            }
            (Subscript(b, _), true) => Subscript(b, script),
            (Superscript(b, _), false) => Superscript(b, script),
            (Superscript(b, u) | Scripts(b, _, u), true) => Scripts(b, script, u),
            (Subscript(b, l) | Scripts(b, l, _), false) => Scripts(b, l, script),
            (b, true) => Subscript(Box::new(b), script),
            (b, false) => Superscript(Box::new(b), script),
        }
    }
}
