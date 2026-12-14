//! Print matrices and row vectors one entry at a time.
use super::*;
use crate::tensors::matrix::{Matrix, Vector};
use numerica::{printer::composite::Grid, tensors::sparse::SparseMatrix};

impl<'a, E, R: PrintableRing<RenderSession<'a, E>>> Printable<RenderSession<'a, E>> for Matrix<R> {
    fn print_to(&self, p: &mut RenderSession<'a, E>) -> PrintResult<RenderSession<'a, E>> {
        p.grid(Grid::matrix(self, p.options.layout.pretty_matrix))
    }
}

impl<'a, E, R: PrintableRing<RenderSession<'a, E>>> Printable<RenderSession<'a, E>>
    for SparseMatrix<R>
{
    fn print_to(&self, p: &mut RenderSession<'a, E>) -> PrintResult<RenderSession<'a, E>> {
        p.grid(Grid::sparse(self, p.options.layout.pretty_matrix))
    }
}

impl<'a, E, R: PrintableRing<RenderSession<'a, E>>> Printable<RenderSession<'a, E>> for Vector<R> {
    fn print_to(&self, p: &mut RenderSession<'a, E>) -> PrintResult<RenderSession<'a, E>> {
        p.grid(Grid::vector(self))
    }
}

impl<'a, E> RenderSession<'a, E> {
    fn grid<R: PrintableRing<Self>>(&mut self, grid: Grid<'_, R>) -> PrintResult<Self> {
        self.visit()?;
        if self.frame.position.signed {
            self.plus()?;
        }
        let range = self.range(grid.rows);
        let start = range.start;
        let initial = self.out.remaining;
        grid.write(
            self,
            self.options.mode,
            range,
            |p, i, j, value| {
                let index = i * grid.cols + j;
                if p.preview_full(initial) {
                    p.at_path(index, |p| {
                        p.omission("Remaining columns exceed preview size", 0)?;
                        Ok(())
                    })?;
                    return Ok(false);
                }
                p.child(index, PrintRole::MatrixEntry(i, j), |p| {
                    grid.field.print_element(value, p)
                })?;
                Ok(j + 1 < grid.cols || !p.preview_full(initial))
            },
            |p, end| {
                let partial = p.page.is_some() && end < grid.rows;
                if partial {
                    p.write_str("<mtr><mtd>")?;
                }
                p.finish_range(start, end, grid.rows, "")?;
                if partial {
                    p.write_str("</mtd></mtr>")?;
                }
                Ok(())
            },
        )
    }
}
