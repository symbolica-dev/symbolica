//! Shared streaming layouts for numeric and symbolic values.
use super::{
    PrintMode, Printed,
    legacy::{PrintOptions, PrintState},
};
use crate::{
    domains::Ring,
    tensors::{
        matrix::{Matrix, Vector},
        sparse::SparseMatrix,
    },
};
use std::{fmt, ops::Range};

/// How to group each part of an inline division.
#[derive(Clone, Copy)]
pub enum Operand {
    Free,
    Product { signed: bool },
    Power,
}

impl PrintMode {
    #[doc(hidden)]
    pub fn fraction_delimiters(self) -> (&'static str, &'static str, &'static str) {
        match self {
            PrintMode::Latex => (r"\frac{", "}{", "}"),
            PrintMode::Typst => ("frac(", ",", ")"),
            PrintMode::MathML => ("<mfrac>", "", "</mfrac>"),
            _ => ("", "/", ""),
        }
    }

    /// In a sum, a negative stacked fraction starts with subtraction.
    /// Inline fractions already get their sign from the numerator.
    #[doc(hidden)]
    pub fn fraction_magnitude<T>(
        self,
        signed: bool,
        magnitude: impl FnOnce() -> Option<T>,
    ) -> Option<T> {
        if signed && !self.fraction_delimiters().0.is_empty() {
            magnitude()
        } else {
            None
        }
    }

    /// Write a nontrivial quotient. A denominator of one is transparent and
    /// the caller forwards the original context directly to the numerator.
    #[doc(hidden)]
    pub fn write_quotient<W: fmt::Write, E: From<fmt::Error>>(
        self,
        out: &mut W,
        signed: bool,
        negative: bool,
        in_power: bool,
        numerator: impl FnOnce(&mut W, Operand) -> Result<Printed<()>, E>,
        denominator: impl FnOnce(&mut W, Operand) -> Result<Printed<()>, E>,
    ) -> Result<Printed<()>, E> {
        let (open, between, close) = self.fraction_delimiters();
        let inline = open.is_empty();
        let fence = inline && in_power;
        if negative {
            out.write_str(if self.is_mathml() {
                r#"<mo form="infix">−</mo>"#
            } else {
                "-"
            })?;
        } else if signed && (!inline || fence) {
            self.write_plus(out)?;
        }
        if fence {
            out.write_char('(')?;
        }
        out.write_str(open)?;
        numerator(
            out,
            if inline {
                Operand::Product {
                    signed: signed && !fence,
                }
            } else {
                Operand::Free
            },
        )?;
        out.write_str(between)?;
        denominator(
            out,
            if inline {
                Operand::Power
            } else {
                Operand::Free
            },
        )?;
        out.write_str(close)?;
        if fence {
            out.write_char(')')?;
        }
        Ok(Printed::shown(()))
    }

    #[doc(hidden)]
    pub fn write_plus(self, out: &mut impl fmt::Write) -> fmt::Result {
        out.write_str(if self.is_mathml() {
            r#"<mo form="infix">+</mo>"#
        } else {
            "+"
        })
    }
}
/// A borrowed, row-major view for writing a matrix or row vector.
pub struct Grid<'a, R: Ring> {
    pub field: &'a R,
    data: Cells<'a, R>,
    pub rows: usize,
    pub cols: usize,
    shape: Shape,
}

enum Cells<'a, R: Ring> {
    Dense(&'a [R::Element]),
    Sparse(&'a SparseMatrix<R>, R::Element),
}

enum Shape {
    Vector,
    Matrix { pretty: bool },
}

impl<'a, R: Ring> Grid<'a, R> {
    pub fn vector(v: &'a Vector<R>) -> Self {
        Self {
            field: &v.field,
            data: Cells::Dense(&v.data),
            rows: 1,
            cols: v.len(),
            shape: Shape::Vector,
        }
    }

    pub fn matrix(m: &'a Matrix<R>, pretty: bool) -> Self {
        Self {
            field: &m.field,
            data: Cells::Dense(&m.data),
            rows: m.nrows(),
            cols: m.ncols(),
            shape: Shape::Matrix { pretty },
        }
    }

    pub fn sparse(m: &'a SparseMatrix<R>, pretty: bool) -> Self {
        Self {
            field: m.field(),
            data: Cells::Sparse(m, m.field().zero()),
            rows: m.nrows() as usize,
            cols: m.ncols() as usize,
            shape: Shape::Matrix { pretty },
        }
    }

    pub(crate) fn write_legacy(
        &self,
        opts: &PrintOptions,
        state: PrintState,
        out: &mut impl fmt::Write,
    ) -> Result<bool, fmt::Error> {
        if state.in_sum {
            opts.mode.write_plus(out)?;
        }
        let child = PrintState {
            level: state.level.saturating_add(1),
            ..PrintState::new()
        };
        self.write(
            out,
            opts.mode,
            0..self.rows,
            |out, _, _, value| {
                opts.write_element(self.field, value, child, out)?;
                Ok(true)
            },
            |_, _| Ok::<_, fmt::Error>(()),
        )
        .map(|r| r.suppressed_unit)
    }

    /// Visit cells in row order. A preview can stop after a cell and append a
    /// marker for the omitted rows before the closing delimiter.
    pub fn write<W: fmt::Write, E: From<fmt::Error>>(
        &self,
        out: &mut W,
        mode: PrintMode,
        rows: Range<usize>,
        mut entry: impl FnMut(&mut W, usize, usize, &R::Element) -> Result<bool, E>,
        finish: impl FnOnce(&mut W, usize) -> Result<(), E>,
    ) -> Result<Printed<()>, E> {
        let (open, row, cell, sep, end_cell, end_row, next, close) = match mode {
            PrintMode::MathML => (
                "<mrow><mo>(</mo><mtable>",
                "<mtr>",
                "<mtd>",
                "",
                "</mtd>",
                "</mtr>",
                "",
                "</mtable><mo>)</mo></mrow>",
            ),
            PrintMode::Latex => (
                r"\begin{pmatrix}",
                "",
                "",
                " & ",
                "",
                "",
                r" \\ ",
                r"\end{pmatrix}",
            ),
            PrintMode::Typst => ("mat(", "", "", ", ", "", "", "; ", ")"),
            _ => match self.shape {
                Shape::Vector => ("{", "", "", ",", "", "", "", "}"),
                Shape::Matrix { pretty: true } => ("[", "[", "", ", ", "", "]", ",\n ", "]"),
                Shape::Matrix { pretty: false } => ("{", "{", "", ",", "", "}", ",", "}"),
            },
        };
        out.write_str(open)?;
        let start = rows.start;
        let mut end = start;
        for i in rows {
            if i != start {
                out.write_str(next)?;
            }
            out.write_str(row)?;
            let mut more = true;
            let mut stored = match &self.data {
                Cells::Sparse(m, _) => m.row_ptrs()[i]..m.row_ptrs()[i + 1],
                Cells::Dense(_) => 0..0,
            };
            for j in 0..self.cols {
                if j > 0 {
                    out.write_str(sep)?;
                }
                out.write_str(cell)?;
                let value = match &self.data {
                    Cells::Dense(data) => &data[i * self.cols + j],
                    Cells::Sparse(m, zero) => {
                        if !stored.is_empty() && m.col_idcs()[stored.start] as usize == j {
                            let k = stored.start;
                            stored.start += 1;
                            &m.values()[k]
                        } else {
                            zero
                        }
                    }
                };
                more = entry(out, i, j, value)?;
                out.write_str(end_cell)?;
                if !more {
                    break;
                }
            }
            out.write_str(end_row)?;
            end = i + 1;
            if !more {
                break;
            }
        }
        finish(out, end)?;
        out.write_str(close)?;
        Ok(Printed::shown(()))
    }
}
