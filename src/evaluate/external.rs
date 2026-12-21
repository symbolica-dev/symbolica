use super::*;

/// A registered external function together with its symbolic tags, numerical
/// implementation, and optional shared instruction body. Each evaluator owns one
/// entry per function; cloned evaluators share bodies. The working stacks of the
/// functions are kept separately, in the evaluator or in an [EvaluatorScratch].
pub struct ExternalFunctionContainer<T> {
    pub(super) export_name: String,
    pub(super) symbol: Symbol,
    pub(super) tags: Vec<Atom>,
    pub(super) fixed_args: Vec<Complex<Rational>>,
    pub(super) imp: Option<Box<dyn ExternalFunction<T>>>,
    pub(super) constant_index: Option<usize>,
    pub(super) body: Option<Arc<FunctionBody>>,
}

#[cfg(feature = "serde")]
impl<T> serde::Serialize for ExternalFunctionContainer<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (
            &self.export_name,
            &self.symbol,
            &self.tags,
            &self.fixed_args,
            &self.constant_index,
            &self.body.as_deref(),
        )
            .serialize(serializer)
    }
}

#[cfg(feature = "serde")]
impl<'de, T: EvaluationDomain> serde::Deserialize<'de> for ExternalFunctionContainer<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let (export_name, symbol, tags, fixed_args, constant_index, body): (
            String,
            Symbol,
            Vec<Atom>,
            Vec<Complex<Rational>>,
            Option<usize>,
            Option<Box<FunctionBody>>,
        ) = serde::Deserialize::deserialize(deserializer)?;

        let mut external = Self {
            export_name,
            symbol,
            tags,
            fixed_args,
            imp: None,
            constant_index,
            body: body.map(Arc::from),
        };
        if external.body.is_none() {
            external.imp = external.fetch_impl_for::<T>();
        }
        Ok(external)
    }
}

#[cfg(feature = "bincode")]
impl<T> bincode::Encode for ExternalFunctionContainer<T> {
    fn encode<E: bincode::enc::Encoder>(
        &self,
        encoder: &mut E,
    ) -> core::result::Result<(), bincode::error::EncodeError> {
        bincode::Encode::encode(&self.export_name, encoder)?;
        bincode::Encode::encode(&self.symbol, encoder)?;
        bincode::Encode::encode(
            &self
                .tags
                .iter()
                .map(|x| x.to_canonical_string())
                .collect::<Vec<_>>(),
            encoder,
        )?;
        bincode::Encode::encode(&self.fixed_args, encoder)?;
        bincode::Encode::encode(&self.constant_index, encoder)?;
        bincode::Encode::encode(&self.body.as_deref(), encoder)
    }
}

#[cfg(feature = "bincode")]
impl<Context, T: EvaluationDomain> bincode::Decode<Context> for ExternalFunctionContainer<T> {
    fn decode<D: bincode::de::Decoder<Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let export_name: String = bincode::Decode::decode(decoder)?;
        let symbol: Symbol = bincode::Decode::decode(decoder)?;
        let tags: Vec<String> = bincode::Decode::decode(decoder)?;
        let fixed_args: Vec<Complex<Rational>> = bincode::Decode::decode(decoder)?;
        let constant_index: Option<usize> = bincode::Decode::decode(decoder)?;
        let body: Option<Box<FunctionBody>> = bincode::Decode::decode(decoder)?;

        let mut external = Self {
            export_name,
            symbol,
            tags: tags.iter().map(|s| crate::parse!(s)).collect(),
            fixed_args,
            imp: None,
            constant_index,
            body: body.map(Arc::from),
        };
        if external.body.is_none() {
            external.imp = external.fetch_impl_for::<T>();
        }

        Ok(external)
    }
}

#[cfg(feature = "bincode")]
impl<'de, Context, T: EvaluationDomain> bincode::BorrowDecode<'de, Context>
    for ExternalFunctionContainer<T>
{
    fn borrow_decode<D: bincode::de::BorrowDecoder<'de, Context = Context>>(
        decoder: &mut D,
    ) -> Result<Self, bincode::error::DecodeError> {
        let export_name: String = bincode::BorrowDecode::borrow_decode(decoder)?;
        let symbol: Symbol = bincode::BorrowDecode::borrow_decode(decoder)?;
        let tags: Vec<String> = bincode::BorrowDecode::borrow_decode(decoder)?;
        let fixed_args: Vec<Complex<Rational>> = bincode::BorrowDecode::borrow_decode(decoder)?;
        let constant_index: Option<usize> = bincode::BorrowDecode::borrow_decode(decoder)?;
        let body: Option<Box<FunctionBody>> = bincode::BorrowDecode::borrow_decode(decoder)?;

        let mut external = Self {
            export_name,
            symbol,
            tags: tags.iter().map(|s| crate::parse!(s)).collect(),
            fixed_args,
            imp: None,
            constant_index,
            body: body.map(Arc::from),
        };
        if external.body.is_none() {
            external.imp = external.fetch_impl_for::<T>();
        }
        Ok(external)
    }
}

impl<T> Clone for ExternalFunctionContainer<T> {
    fn clone(&self) -> Self {
        Self {
            export_name: self.export_name.clone(),
            symbol: self.symbol,
            tags: self.tags.clone(),
            fixed_args: self.fixed_args.clone(),
            imp: self.imp.clone(),
            constant_index: self.constant_index,
            body: self.body.clone(),
        }
    }
}

impl<T> std::fmt::Debug for ExternalFunctionContainer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExternalFunctionContainer")
            .field("export_name", &self.export_name)
            .field("eval_name", &self.symbol)
            .field("tags", &self.tags)
            .field("fixed_args", &self.fixed_args)
            .field("imp", &self.imp.is_some())
            .field("constant_index", &self.constant_index)
            .field("body", &self.body.is_some())
            .finish()
    }
}

impl<T> std::hash::Hash for ExternalFunctionContainer<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.export_name.hash(state);
        self.symbol.hash(state);
        for tag in &self.tags {
            tag.hash(state);
        }
    }
}

impl<T> PartialEq for ExternalFunctionContainer<T> {
    fn eq(&self, other: &Self) -> bool {
        self.export_name == other.export_name
            && self.symbol == other.symbol
            && self.tags == other.tags
            && self.fixed_args == other.fixed_args
    }
}

impl<T> Eq for ExternalFunctionContainer<T> {}

impl<T> ExternalFunctionContainer<T> {
    pub(super) fn new(symbol: Symbol, tags: Vec<Atom>, fixed_args: Vec<Complex<Rational>>) -> Self {
        let mut export_name = symbol
            .get_ascii_name()
            .ok_or_else(|| {
                format!(
                    "No ASCII name for symbol {symbol} available, which is needed for exporting"
                )
            })
            .unwrap();

        // A generator receives the chosen name, so it can use escaped tags.
        // Preserve the historical names for fixed snippets and externally
        // supplied functions, whose definitions may already depend on them.
        let escape_tags = symbol
            .get_evaluation_info()
            .is_some_and(EvaluationInfo::has_cpp_generator);
        for t in &tags {
            export_name += "_";
            let tag = t.to_canonical_string();
            if escape_tags {
                // Escape underscores as well to keep the encoding injective.
                for byte in tag.bytes() {
                    if byte.is_ascii_alphanumeric() {
                        export_name.push(byte as char);
                    } else {
                        export_name += &format!("_{byte:02x}");
                    }
                }
            } else {
                export_name += &tag;
            }
        }

        Self {
            export_name,
            symbol,
            tags,
            fixed_args,
            imp: None,
            constant_index: None,
            body: None,
        }
    }

    pub(super) fn with_body(symbol: Symbol, tags: Vec<Atom>, body: Arc<FunctionBody>) -> Self {
        let mut container = Self::new(symbol, tags, vec![]);
        container.body = Some(body);
        container
    }

    pub(super) fn export_name(&self) -> &str {
        &self.export_name
    }

    /// Return whether the function refers to symbolic data that depends on the Symbolica
    /// state: a symbol that is not a fixed built-in, tags, or such calls in its body.
    pub fn uses_symbolic_state(&self) -> bool {
        !self.symbol.is_fixed_builtin()
            || !self.tags.is_empty()
            || self.body.as_ref().is_some_and(|body| {
                body.instructions
                    .iter()
                    .any(|(instruction, _)| instruction.uses_symbolic_state())
            })
    }

    pub(super) fn tag_views(&self) -> Vec<AtomView<'_>> {
        self.tags.iter().map(|x| x.as_view()).collect()
    }

    /// Resolve the implementation for one ring, symbol and tag list.
    pub(super) fn resolve_ring_callback<R: crate::domains::Ring + 'static>(
        &self,
        ring: &R,
    ) -> Result<crate::atom::EvalFn<R::Element>, EvaluationError> {
        let undefined = || EvaluationError::UndefinedFunction {
            expression: self.symbol.to_atom(),
        };
        let info = self.symbol.get_evaluation_info().ok_or_else(undefined)?;
        if self.tags.len() != info.get_tag_count() {
            return Err(EvaluationError::WrongNumberOfArguments {
                function: self.symbol,
                expected: info.get_tag_count(),
                actual: self.tags.len(),
            });
        }
        info.ring_evaluator(ring, &self.tag_views())
            .ok_or_else(undefined)?
            .map_err(|reason| EvaluationError::EvaluationFailed {
                expression: self.symbol.call(&self.tags),
                reason,
            })
    }

    /// Resolve a registered constant or fixed-argument function in the target domain.
    pub(super) fn evaluate_constant<T2: EvaluationDomain>(
        &self,
        binary_prec: u32,
    ) -> Result<T2, String> {
        let info = self
            .symbol
            .get_evaluation_info()
            .ok_or_else(|| format!("External constant '{}' does not have evaluation info", self))?;
        let tags = self.tag_views();
        if self.fixed_args.is_empty() {
            T2::try_from_complex_float(info.evaluate_constant(&tags, binary_prec)?)
        } else {
            let args = self
                .fixed_args
                .iter()
                .map(|c| {
                    T2::try_from_complex_float(Complex::new(
                        c.re.to_multi_prec_float(binary_prec),
                        c.im.to_multi_prec_float(binary_prec),
                    ))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let eval = T2::resolve_function(&tags, info)
                .ok_or_else(|| format!("External constant '{}' has no implementation", self))?;
            Ok(eval(&args))
        }
    }

    pub(super) fn map<T2: EvaluationDomain>(&self) -> ExternalFunctionContainer<T2> {
        let imp = if self.body.is_none() {
            self.fetch_impl_for::<T2>()
        } else {
            None
        };
        self.with_implementation(imp)
    }

    pub(super) fn with_implementation<T2>(
        &self,
        imp: Option<Box<dyn ExternalFunction<T2>>>,
    ) -> ExternalFunctionContainer<T2> {
        ExternalFunctionContainer {
            export_name: self.export_name.clone(),
            symbol: self.symbol,
            tags: self.tags.clone(),
            fixed_args: self.fixed_args.clone(),
            imp,
            constant_index: self.constant_index,
            body: self.body.clone(),
        }
    }

    #[cfg(symbolica_jit_native)]
    pub(super) fn callable(&self) -> Option<Box<dyn ExternalFunction<T>>> {
        self.imp.clone()
    }

    pub(super) fn fetch_impl_for<T2: EvaluationDomain>(
        &self,
    ) -> Option<Box<dyn ExternalFunction<T2>>> {
        let info = self.symbol.get_evaluation_info()?;
        let tags = self.tag_views();
        T2::resolve_function(&tags, info)
    }

    #[cfg(feature = "native_code_generation")]
    pub(super) fn cpp(&self) -> Option<std::borrow::Cow<'_, str>> {
        self.symbol
            .get_evaluation_info()?
            .generate_cpp(self.export_name(), &self.tag_views())
    }
}

impl<T> std::fmt::Display for ExternalFunctionContainer<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.export_name())
    }
}

/// An external function implementation that can be registered on
/// [`crate::atom::EvaluationInfo`] and called by an evaluator.
pub trait ExternalFunction<T>: Fn(&[T]) -> T + Send + Sync + DynClone + Send + Sync {}
dyn_clone::clone_trait_object!(<T> ExternalFunction<T>);
impl<T, F: Clone + Send + Sync + Fn(&[T]) -> T + Send + Sync> ExternalFunction<T> for F {}
