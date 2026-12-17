use std::collections::VecDeque;

use faer::linalg::solvers::Solve;
use faer::sparse::linalg::solvers::{Llt, Lu};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Mat, Par, Side};
use nalgebra::{Cholesky, DMatrix, DVector, SymmetricEigen, LU};

use crate::error::NossdyncError;

/// Sparse matrix in Coordinate (COO) triplet format.
#[derive(Debug, Clone)]
pub struct CooMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub rows: Vec<usize>,
    pub cols: Vec<usize>,
    pub values: Vec<f64>,
}

impl CooMatrix {
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            rows: Vec::new(),
            cols: Vec::new(),
            values: Vec::new(),
        }
    }

    pub fn with_capacity(nrows: usize, ncols: usize, capacity: usize) -> Self {
        Self {
            nrows,
            ncols,
            rows: Vec::with_capacity(capacity),
            cols: Vec::with_capacity(capacity),
            values: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn push(&mut self, row: usize, col: usize, value: f64) {
        self.rows.push(row);
        self.cols.push(col);
        self.values.push(value);
    }

    pub fn nnz_raw(&self) -> usize {
        self.values.len()
    }

    /// Converts COO triplets to Compressed Sparse Column (CSC) format,
    /// summing duplicate `(row, col)` entries and sorting row indices per column.
    pub fn to_csc(&self) -> Result<CscMatrix, NossdyncError> {
        for (&r, &c) in self.rows.iter().zip(self.cols.iter()) {
            if r >= self.nrows || c >= self.ncols {
                return Err(NossdyncError::DimensionMismatch(format!(
                    "COO entry ({r}, {c}) out of bounds for {}x{} matrix",
                    self.nrows, self.ncols
                )));
            }
        }

        let mut col_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.ncols];
        for ((&r, &c), &v) in self
            .rows
            .iter()
            .zip(self.cols.iter())
            .zip(self.values.iter())
        {
            if v != 0.0 {
                col_entries[c].push((r, v));
            }
        }

        let mut col_ptr = Vec::with_capacity(self.ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);

        for mut entries in col_entries {
            if !entries.is_empty() {
                entries.sort_unstable_by_key(|&(r, _)| r);
                let mut cur_r = entries[0].0;
                let mut acc = entries[0].1;
                for &(r, v) in &entries[1..] {
                    if r == cur_r {
                        acc += v;
                    } else {
                        if acc != 0.0 {
                            row_idx.push(cur_r);
                            values.push(acc);
                        }
                        cur_r = r;
                        acc = v;
                    }
                }
                if acc != 0.0 {
                    row_idx.push(cur_r);
                    values.push(acc);
                }
            }
            col_ptr.push(row_idx.len());
        }

        Ok(CscMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    pub fn to_csr(&self) -> Result<CsrMatrix, NossdyncError> {
        Ok(self.to_csc()?.to_csr())
    }

    pub fn to_dense(&self) -> Result<DMatrix<f64>, NossdyncError> {
        Ok(self.to_csc()?.to_dense())
    }
}

/// Sparse matrix in Compressed Sparse Column (CSC) format with sorted row indices per column.
#[derive(Debug, Clone)]
pub struct CscMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl CscMatrix {
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            col_ptr: vec![0; ncols + 1],
            row_idx: Vec::new(),
            values: Vec::new(),
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(n);
        let values = vec![1.0; n];
        for i in 0..n {
            col_ptr.push(i);
            row_idx.push(i);
        }
        col_ptr.push(n);
        Self {
            nrows: n,
            ncols: n,
            col_ptr,
            row_idx,
            values,
        }
    }

    pub fn from_coo(coo: &CooMatrix) -> Result<Self, NossdyncError> {
        coo.to_csc()
    }

    pub fn from_dense(dense: &DMatrix<f64>, tol: f64) -> Self {
        let nrows = dense.nrows();
        let ncols = dense.ncols();
        let mut col_ptr = Vec::with_capacity(ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);

        for c in 0..ncols {
            for r in 0..nrows {
                let v = dense[(r, c)];
                if v.abs() > tol {
                    row_idx.push(r);
                    values.push(v);
                }
            }
            col_ptr.push(row_idx.len());
        }

        Self {
            nrows,
            ncols,
            col_ptr,
            row_idx,
            values,
        }
    }

    pub fn to_dense(&self) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(self.nrows, self.ncols);
        for c in 0..self.ncols {
            for p in self.col_ptr[c]..self.col_ptr[c + 1] {
                out[(self.row_idx[p], c)] = self.values[p];
            }
        }
        out
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    pub fn get(&self, row: usize, col: usize) -> f64 {
        if row >= self.nrows || col >= self.ncols {
            return 0.0;
        }
        let start = self.col_ptr[col];
        let end = self.col_ptr[col + 1];
        match self.row_idx[start..end].binary_search(&row) {
            Ok(offset) => self.values[start + offset],
            Err(_) => 0.0,
        }
    }

    pub fn transpose(&self) -> Self {
        let mut row_counts = vec![0usize; self.nrows];
        for &r in &self.row_idx {
            row_counts[r] += 1;
        }

        let mut col_ptr = Vec::with_capacity(self.nrows + 1);
        let mut sum = 0usize;
        col_ptr.push(0);
        for &cnt in &row_counts {
            sum += cnt;
            col_ptr.push(sum);
        }

        let mut next = col_ptr[..self.nrows].to_vec();
        let mut row_idx = vec![0usize; self.nnz()];
        let mut values = vec![0.0; self.nnz()];

        for c in 0..self.ncols {
            for p in self.col_ptr[c]..self.col_ptr[c + 1] {
                let r = self.row_idx[p];
                let dst = next[r];
                row_idx[dst] = c;
                values[dst] = self.values[p];
                next[r] += 1;
            }
        }

        Self {
            nrows: self.ncols,
            ncols: self.nrows,
            col_ptr,
            row_idx,
            values,
        }
    }

    pub fn to_csr(&self) -> CsrMatrix {
        let t = self.transpose();
        CsrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            row_ptr: t.col_ptr,
            col_idx: t.row_idx,
            values: t.values,
        }
    }

    /// Computes `y = self * x` without allocations.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        debug_assert_eq!(x.len(), self.ncols);
        debug_assert_eq!(y.len(), self.nrows);
        y.fill(0.0);
        for c in 0..self.ncols {
            let xc = x[c];
            if xc == 0.0 {
                continue;
            }
            for p in self.col_ptr[c]..self.col_ptr[c + 1] {
                y[self.row_idx[p]] += self.values[p] * xc;
            }
        }
    }

    pub fn mul_vec(&self, x: &DVector<f64>) -> DVector<f64> {
        let mut y = DVector::zeros(self.nrows);
        self.spmv(x.as_slice(), y.as_mut_slice());
        y
    }

    pub fn mul_mat(&self, b: &DMatrix<f64>) -> DMatrix<f64> {
        let mut out = DMatrix::zeros(self.nrows, b.ncols());
        for j in 0..b.ncols() {
            let x_col = b.column(j);
            let mut y_col = out.column_mut(j);
            for c in 0..self.ncols {
                let xc = x_col[c];
                if xc == 0.0 {
                    continue;
                }
                for p in self.col_ptr[c]..self.col_ptr[c + 1] {
                    y_col[self.row_idx[p]] += self.values[p] * xc;
                }
            }
        }
        out
    }

    /// Extracts the submatrix `self[row_indices, col_indices]` in O(nnz) time.
    pub fn submatrix(&self, row_indices: &[usize], col_indices: &[usize]) -> Self {
        let mut row_map = vec![None; self.nrows];
        for (new_r, &old_r) in row_indices.iter().enumerate() {
            row_map[old_r] = Some(new_r);
        }

        let mut col_ptr = Vec::with_capacity(col_indices.len() + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);

        for &old_c in col_indices {
            let mut col_entries = Vec::new();
            for p in self.col_ptr[old_c]..self.col_ptr[old_c + 1] {
                if let Some(new_r) = row_map[self.row_idx[p]] {
                    col_entries.push((new_r, self.values[p]));
                }
            }
            col_entries.sort_unstable_by_key(|&(r, _)| r);
            for (r, v) in col_entries {
                row_idx.push(r);
                values.push(v);
            }
            col_ptr.push(row_idx.len());
        }

        Self {
            nrows: row_indices.len(),
            ncols: col_indices.len(),
            col_ptr,
            row_idx,
            values,
        }
    }

    /// Computes `alpha * self + beta * other`.
    pub fn add_scaled(
        &self,
        alpha: f64,
        other: &Self,
        beta: f64,
    ) -> Result<Self, NossdyncError> {
        if self.nrows != other.nrows || self.ncols != other.ncols {
            return Err(NossdyncError::DimensionMismatch(format!(
                "cannot add {}x{} and {}x{} sparse matrices",
                self.nrows, self.ncols, other.nrows, other.ncols
            )));
        }

        let mut col_ptr = Vec::with_capacity(self.ncols + 1);
        let mut row_idx = Vec::new();
        let mut values = Vec::new();
        col_ptr.push(0);

        for c in 0..self.ncols {
            let mut p1 = self.col_ptr[c];
            let end1 = self.col_ptr[c + 1];
            let mut p2 = other.col_ptr[c];
            let end2 = other.col_ptr[c + 1];

            while p1 < end1 && p2 < end2 {
                let r1 = self.row_idx[p1];
                let r2 = other.row_idx[p2];
                if r1 < r2 {
                    let v = alpha * self.values[p1];
                    if v != 0.0 {
                        row_idx.push(r1);
                        values.push(v);
                    }
                    p1 += 1;
                } else if r2 < r1 {
                    let v = beta * other.values[p2];
                    if v != 0.0 {
                        row_idx.push(r2);
                        values.push(v);
                    }
                    p2 += 1;
                } else {
                    let v = alpha * self.values[p1] + beta * other.values[p2];
                    if v != 0.0 {
                        row_idx.push(r1);
                        values.push(v);
                    }
                    p1 += 1;
                    p2 += 1;
                }
            }
            while p1 < end1 {
                let v = alpha * self.values[p1];
                if v != 0.0 {
                    row_idx.push(self.row_idx[p1]);
                    values.push(v);
                }
                p1 += 1;
            }
            while p2 < end2 {
                let v = beta * other.values[p2];
                if v != 0.0 {
                    row_idx.push(other.row_idx[p2]);
                    values.push(v);
                }
                p2 += 1;
            }
            col_ptr.push(row_idx.len());
        }

        Ok(Self {
            nrows: self.nrows,
            ncols: self.ncols,
            col_ptr,
            row_idx,
            values,
        })
    }

    pub fn is_symmetric(&self, tol: f64) -> bool {
        if self.nrows != self.ncols {
            return false;
        }
        for c in 0..self.ncols {
            for p in self.col_ptr[c]..self.col_ptr[c + 1] {
                let r = self.row_idx[p];
                let v = self.values[p];
                if (v - self.get(c, r)).abs() > tol {
                    return false;
                }
            }
        }
        true
    }

    pub fn symmetrize(&self) -> Result<Self, NossdyncError> {
        let t = self.transpose();
        self.add_scaled(0.5, &t, 0.5)
    }
}

/// Sparse matrix in Compressed Sparse Row (CSR) format.
#[derive(Debug, Clone)]
pub struct CsrMatrix {
    pub nrows: usize,
    pub ncols: usize,
    pub row_ptr: Vec<usize>,
    pub col_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl CsrMatrix {
    pub fn to_csc(&self) -> CscMatrix {
        let as_csc_t = CscMatrix {
            nrows: self.ncols,
            ncols: self.nrows,
            col_ptr: self.row_ptr.clone(),
            row_idx: self.col_idx.clone(),
            values: self.values.clone(),
        };
        as_csc_t.transpose()
    }
}

/// Symmetry / definiteness hint for sparse direct factorization backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixSymmetry {
    SymmetricPositiveDefinite,
    SymmetricIndefinite,
    Unsymmetric,
}

/// Pluggable sparse direct factorization handle (ready for `faer`, MUMPS, or MKL PARDISO).
pub trait SparseFactorization: Send + Sync {
    fn dim(&self) -> usize;

    fn solve_vec(&self, b: &DVector<f64>) -> Result<DVector<f64>, NossdyncError>;

    fn solve_mat(&self, b: &DMatrix<f64>) -> Result<DMatrix<f64>, NossdyncError> {
        let n = self.dim();
        if b.nrows() != n {
            return Err(NossdyncError::DimensionMismatch(format!(
                "RHS has {} rows, expected {n}",
                b.nrows()
            )));
        }
        let mut out = DMatrix::zeros(n, b.ncols());
        for j in 0..b.ncols() {
            let rhs = b.column(j).into_owned();
            let sol = self.solve_vec(&rhs)?;
            out.set_column(j, &sol);
        }
        Ok(out)
    }
}

/// Pluggable sparse solver backend factory.
pub trait SparseSolverBackend: Send + Sync {
    type Factorization: SparseFactorization;

    fn name(&self) -> &'static str;

    fn factorize(
        &self,
        matrix: &CscMatrix,
        symmetry: MatrixSymmetry,
    ) -> Result<Self::Factorization, NossdyncError>;
}

/// Dense Cholesky backend wrapping `nalgebra::Cholesky` (reference / small-system backend).
#[derive(Debug, Clone, Copy, Default)]
pub struct DenseCholeskyBackend;

pub struct DenseCholeskyFactorization {
    dim: usize,
    chol: Cholesky<f64, nalgebra::Dyn>,
}

impl SparseFactorization for DenseCholeskyFactorization {
    fn dim(&self) -> usize {
        self.dim
    }

    fn solve_vec(&self, b: &DVector<f64>) -> Result<DVector<f64>, NossdyncError> {
        if b.len() != self.dim {
            return Err(NossdyncError::DimensionMismatch(format!(
                "RHS length {}, expected {}",
                b.len(),
                self.dim
            )));
        }
        Ok(self.chol.solve(b))
    }

    fn solve_mat(&self, b: &DMatrix<f64>) -> Result<DMatrix<f64>, NossdyncError> {
        if b.nrows() != self.dim {
            return Err(NossdyncError::DimensionMismatch(format!(
                "RHS rows {}, expected {}",
                b.nrows(),
                self.dim
            )));
        }
        Ok(self.chol.solve(b))
    }
}

impl SparseSolverBackend for DenseCholeskyBackend {
    type Factorization = DenseCholeskyFactorization;

    fn name(&self) -> &'static str {
        "DenseCholesky"
    }

    fn factorize(
        &self,
        matrix: &CscMatrix,
        _symmetry: MatrixSymmetry,
    ) -> Result<Self::Factorization, NossdyncError> {
        if matrix.nrows != matrix.ncols {
            return Err(NossdyncError::DimensionMismatch(format!(
                "matrix is {}x{}, expected square",
                matrix.nrows, matrix.ncols
            )));
        }
        let dense = matrix.to_dense();
        let chol = Cholesky::new(dense).ok_or(NossdyncError::NotPositiveDefinite("matrix"))?;
        Ok(DenseCholeskyFactorization {
            dim: matrix.nrows,
            chol,
        })
    }
}

/// Dense LU backend wrapping `nalgebra::LU` (supports indefinite and unsymmetric matrices).
#[derive(Debug, Clone, Copy, Default)]
pub struct DenseLuBackend;

pub struct DenseLuFactorization {
    dim: usize,
    lu: LU<f64, nalgebra::Dyn, nalgebra::Dyn>,
}

impl SparseFactorization for DenseLuFactorization {
    fn dim(&self) -> usize {
        self.dim
    }

    fn solve_vec(&self, b: &DVector<f64>) -> Result<DVector<f64>, NossdyncError> {
        if b.len() != self.dim {
            return Err(NossdyncError::DimensionMismatch(format!(
                "RHS length {}, expected {}",
                b.len(),
                self.dim
            )));
        }
        self.lu
            .solve(b)
            .ok_or(NossdyncError::SingularMatrix("dense LU"))
    }

    fn solve_mat(&self, b: &DMatrix<f64>) -> Result<DMatrix<f64>, NossdyncError> {
        if b.nrows() != self.dim {
            return Err(NossdyncError::DimensionMismatch(format!(
                "RHS rows {}, expected {}",
                b.nrows(),
                self.dim
            )));
        }
        self.lu
            .solve(b)
            .ok_or(NossdyncError::SingularMatrix("dense LU"))
    }
}

impl SparseSolverBackend for DenseLuBackend {
    type Factorization = DenseLuFactorization;

    fn name(&self) -> &'static str {
        "DenseLU"
    }

    fn factorize(
        &self,
        matrix: &CscMatrix,
        _symmetry: MatrixSymmetry,
    ) -> Result<Self::Factorization, NossdyncError> {
        if matrix.nrows != matrix.ncols {
            return Err(NossdyncError::DimensionMismatch(format!(
                "matrix is {}x{}, expected square",
                matrix.nrows, matrix.ncols
            )));
        }
        let dense = matrix.to_dense();
        let lu = LU::new(dense);
        if !lu.is_invertible() {
            return Err(NossdyncError::SingularMatrix("dense LU"));
        }
        Ok(DenseLuFactorization {
            dim: matrix.nrows,
            lu,
        })
    }
}

/// Pure-Rust sparse simplicial `L D L^T` solver with Reverse Cuthill-McKee (RCM) ordering.
#[derive(Debug, Clone, Copy, Default)]
pub struct SparseLdltBackend;

/// Factored `P A P^T = L D L^T` representation.
pub struct SparseLdltFactorization {
    dim: usize,
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    /// Strictly lower triangular `L` (unit diagonal is implicit).
    l_col_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_values: Vec<f64>,
    d: Vec<f64>,
}

/// Computes a Reverse Cuthill-McKee bandwidth-reducing permutation for a symmetric CSC matrix.
fn reverse_cuthill_mckee(matrix: &CscMatrix) -> Vec<usize> {
    let n = matrix.nrows;
    if n <= 2 {
        return (0..n).collect();
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for c in 0..n {
        for p in matrix.col_ptr[c]..matrix.col_ptr[c + 1] {
            let r = matrix.row_idx[p];
            if r != c {
                adj[c].push(r);
                adj[r].push(c);
            }
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let mut degree: Vec<usize> = adj.iter().map(|v| v.len()).collect();
    for nbrs in &mut adj {
        nbrs.sort_unstable_by_key(|&u| degree[u]);
    }
    let _ = &mut degree;

    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut queue = VecDeque::new();

    // Order components starting from minimum-degree unvisited node.
    let mut nodes_by_deg: Vec<usize> = (0..n).collect();
    nodes_by_deg.sort_unstable_by_key(|&u| adj[u].len());

    for start in nodes_by_deg {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }

    order.reverse();
    order
}

impl SparseFactorization for SparseLdltFactorization {
    fn dim(&self) -> usize {
        self.dim
    }

    fn solve_vec(&self, b: &DVector<f64>) -> Result<DVector<f64>, NossdyncError> {
        if b.len() != self.dim {
            return Err(NossdyncError::DimensionMismatch(format!(
                "RHS length {}, expected {}",
                b.len(),
                self.dim
            )));
        }

        let n = self.dim;
        let mut x = vec![0.0; n];
        for new_i in 0..n {
            x[new_i] = b[self.perm[new_i]];
        }

        // Forward solve: L y = P b
        for j in 0..n {
            let xj = x[j];
            if xj == 0.0 {
                continue;
            }
            for p in self.l_col_ptr[j]..self.l_col_ptr[j + 1] {
                x[self.l_row_idx[p]] -= self.l_values[p] * xj;
            }
        }

        // Diagonal solve: D z = y
        for j in 0..n {
            x[j] /= self.d[j];
        }

        // Backward solve: L^T w = z
        for j in (0..n).rev() {
            let mut sum = x[j];
            for p in self.l_col_ptr[j]..self.l_col_ptr[j + 1] {
                sum -= self.l_values[p] * x[self.l_row_idx[p]];
            }
            x[j] = sum;
        }

        let mut out = DVector::zeros(n);
        for new_i in 0..n {
            out[self.perm[new_i]] = x[new_i];
        }
        let _ = &self.inv_perm;
        Ok(out)
    }
}

impl SparseSolverBackend for SparseLdltBackend {
    type Factorization = SparseLdltFactorization;

    fn name(&self) -> &'static str {
        "SparseLDLT(RCM)"
    }

    fn factorize(
        &self,
        matrix: &CscMatrix,
        symmetry: MatrixSymmetry,
    ) -> Result<Self::Factorization, NossdyncError> {
        if matrix.nrows != matrix.ncols {
            return Err(NossdyncError::DimensionMismatch(format!(
                "matrix is {}x{}, expected square",
                matrix.nrows, matrix.ncols
            )));
        }
        if symmetry == MatrixSymmetry::Unsymmetric {
            return Err(NossdyncError::InvalidParameter(
                "SparseLdltBackend requires a symmetric matrix",
            ));
        }

        let n = matrix.nrows;
        let sym_mat = if matrix.is_symmetric(1e-12) {
            matrix.clone()
        } else {
            matrix.symmetrize()?
        };

        let perm = reverse_cuthill_mckee(&sym_mat);
        let mut inv_perm = vec![0usize; n];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }

        // Permute into P A P^T (only lower triangle rows i >= j needed).
        let mut p_col_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for old_c in 0..n {
            let new_c = inv_perm[old_c];
            for p in sym_mat.col_ptr[old_c]..sym_mat.col_ptr[old_c + 1] {
                let new_r = inv_perm[sym_mat.row_idx[p]];
                if new_r >= new_c {
                    p_col_entries[new_c].push((new_r, sym_mat.values[p]));
                }
            }
        }
        for col in &mut p_col_entries {
            col.sort_unstable_by_key(|&(r, _)| r);
        }

        let mut l_col_ptr = Vec::with_capacity(n + 1);
        let mut l_row_idx: Vec<usize> = Vec::new();
        let mut l_values: Vec<f64> = Vec::new();
        let mut d = vec![0.0; n];
        l_col_ptr.push(0);

        // row_cols[i] stores previous columns k < i where L[i, k] != 0.
        let mut row_cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        let mut w = vec![0.0; n];
        let mut is_touched = vec![false; n];
        let mut touched = Vec::new();
        let mut max_diag = 0.0f64;

        for j in 0..n {
            touched.clear();
            for &(r, v) in &p_col_entries[j] {
                if !is_touched[r] {
                    is_touched[r] = true;
                    touched.push(r);
                }
                w[r] += v;
            }

            // Subtract sum_{k < j: L[j,k] != 0} L[:, k] * D[k] * L[j, k]
            let deps = std::mem::take(&mut row_cols[j]);
            for (k, l_jk) in deps {
                let scale = -d[k] * l_jk;
                let start = l_col_ptr[k];
                let end = l_col_ptr[k + 1];
                // Advance to rows >= j in sorted column k of L.
                let slice_rows = &l_row_idx[start..end];
                let pos = slice_rows.partition_point(|&r| r < j);
                for p in (start + pos)..end {
                    let r = l_row_idx[p];
                    if !is_touched[r] {
                        is_touched[r] = true;
                        touched.push(r);
                    }
                    w[r] += scale * l_values[p];
                }
            }

            let dj = w[j];
            if !dj.is_finite() {
                return Err(NossdyncError::SingularMatrix("SparseLDLT"));
            }
            if symmetry == MatrixSymmetry::SymmetricPositiveDefinite && dj <= 0.0 {
                return Err(NossdyncError::NotPositiveDefinite("SparseLDLT"));
            }
            max_diag = max_diag.max(dj.abs());
            if dj.abs() <= 1e-14 * max_diag.max(1.0) {
                return Err(NossdyncError::SingularMatrix("SparseLDLT"));
            }
            d[j] = dj;

            touched.sort_unstable();
            for &r in &touched {
                let val = w[r];
                w[r] = 0.0;
                is_touched[r] = false;
                if r > j {
                    let l_rj = val / dj;
                    if l_rj.abs() > 1e-15 {
                        l_row_idx.push(r);
                        l_values.push(l_rj);
                        row_cols[r].push((j, l_rj));
                    }
                }
            }
            l_col_ptr.push(l_row_idx.len());
        }

        Ok(SparseLdltFactorization {
            dim: n,
            perm,
            inv_perm,
            l_col_ptr,
            l_row_idx,
            l_values,
            d,
        })
    }
}

/// Pure-Rust supernodal sparse direct solver backend powered by `faer`
/// (AMD fill-reducing ordering + Rayon parallelism + SIMD kernels).
#[derive(Debug, Clone, Copy, Default)]
pub struct FaerSparseBackend;

enum FaerFactorInner {
    Llt(Llt<usize, f64>),
    Lu(Lu<usize, f64>),
}

/// Factored sparse handle backed by `faer` (`Llt` for SPD, `Lu` for indefinite/unsymmetric).
pub struct FaerSparseFactorization {
    dim: usize,
    inner: FaerFactorInner,
}

impl SparseFactorization for FaerSparseFactorization {
    fn dim(&self) -> usize {
        self.dim
    }

    fn solve_vec(&self, b: &DVector<f64>) -> Result<DVector<f64>, NossdyncError> {
        if b.len() != self.dim {
            return Err(NossdyncError::DimensionMismatch(format!(
                "RHS length {}, expected {}",
                b.len(),
                self.dim
            )));
        }
        let mut rhs = Mat::<f64>::from_fn(self.dim, 1, |r, _| b[r]);
        match &self.inner {
            FaerFactorInner::Llt(llt) => llt.solve_in_place(rhs.as_mut()),
            FaerFactorInner::Lu(lu) => lu.solve_in_place(rhs.as_mut()),
        }
        Ok(DVector::from_fn(self.dim, |r, _| rhs[(r, 0)]))
    }

    fn solve_mat(&self, b: &DMatrix<f64>) -> Result<DMatrix<f64>, NossdyncError> {
        if b.nrows() != self.dim {
            return Err(NossdyncError::DimensionMismatch(format!(
                "RHS rows {}, expected {}",
                b.nrows(),
                self.dim
            )));
        }
        let ncols = b.ncols();
        let mut rhs = Mat::<f64>::from_fn(self.dim, ncols, |r, c| b[(r, c)]);
        match &self.inner {
            FaerFactorInner::Llt(llt) => llt.solve_in_place(rhs.as_mut()),
            FaerFactorInner::Lu(lu) => lu.solve_in_place(rhs.as_mut()),
        }
        Ok(DMatrix::from_fn(self.dim, ncols, |r, c| rhs[(r, c)]))
    }
}

impl SparseSolverBackend for FaerSparseBackend {
    type Factorization = FaerSparseFactorization;

    fn name(&self) -> &'static str {
        "faer(supernodal)"
    }

    fn factorize(
        &self,
        matrix: &CscMatrix,
        symmetry: MatrixSymmetry,
    ) -> Result<Self::Factorization, NossdyncError> {
        if matrix.nrows != matrix.ncols {
            return Err(NossdyncError::DimensionMismatch(format!(
                "matrix is {}x{}, expected square",
                matrix.nrows, matrix.ncols
            )));
        }
        let n = matrix.nrows;
        faer::set_global_parallelism(Par::rayon(0));

        let inner = match symmetry {
            MatrixSymmetry::SymmetricPositiveDefinite => {
                // Extract lower triangle (r >= c) directly from sorted CSC without dense conversion.
                let mut l_col_ptr = Vec::with_capacity(n + 1);
                let mut l_row_idx = Vec::with_capacity(matrix.nnz() / 2 + n);
                let mut l_values = Vec::with_capacity(matrix.nnz() / 2 + n);
                l_col_ptr.push(0);
                for c in 0..n {
                    let start = matrix.col_ptr[c];
                    let end = matrix.col_ptr[c + 1];
                    let rows = &matrix.row_idx[start..end];
                    let pos = rows.partition_point(|&r| r < c);
                    for p in (start + pos)..end {
                        l_row_idx.push(matrix.row_idx[p]);
                        l_values.push(matrix.values[p]);
                    }
                    l_col_ptr.push(l_row_idx.len());
                }
                let sym = SymbolicSparseColMatRef::new_checked(n, n, &l_col_ptr, None, &l_row_idx);
                let sp_mat = SparseColMatRef::new(sym, &l_values);
                let llt = sp_mat
                    .sp_cholesky(Side::Lower)
                    .map_err(|_| NossdyncError::NotPositiveDefinite("faer LLT"))?;
                FaerFactorInner::Llt(llt)
            }
            MatrixSymmetry::SymmetricIndefinite | MatrixSymmetry::Unsymmetric => {
                let sym = SymbolicSparseColMatRef::new_checked(
                    n,
                    n,
                    &matrix.col_ptr,
                    None,
                    &matrix.row_idx,
                );
                let sp_mat = SparseColMatRef::new(sym, &matrix.values);
                let lu = sp_mat
                    .sp_lu()
                    .map_err(|_| NossdyncError::SingularMatrix("faer LU"))?;
                FaerFactorInner::Lu(lu)
            }
        };

        Ok(FaerSparseFactorization { dim: n, inner })
    }
}

/// Solution of a generalized symmetric eigenvalue problem `K phi = lambda M phi`.
#[derive(Debug, Clone)]
pub struct EigenSolution {
    /// Eigenvalues `lambda = omega^2` sorted in ascending order.
    pub eigenvalues: DVector<f64>,
    /// `M`-orthonormal eigenvectors (`Phi^T M Phi = I`), one per column.
    pub eigenvectors: DMatrix<f64>,
}

/// Pluggable generalized eigensolver trait (ready for `arpack-ng`).
pub trait GeneralizedEigensolver {
    fn solve_smallest(
        &self,
        k: &CscMatrix,
        m: &CscMatrix,
        n_modes: usize,
        shift: f64,
    ) -> Result<EigenSolution, NossdyncError>;
}

/// Dense generalized eigensolver via Cholesky of `M` and `nalgebra::SymmetricEigen`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DenseEigenSolver;

impl GeneralizedEigensolver for DenseEigenSolver {
    fn solve_smallest(
        &self,
        k: &CscMatrix,
        m: &CscMatrix,
        n_modes: usize,
        _shift: f64,
    ) -> Result<EigenSolution, NossdyncError> {
        let n = k.nrows;
        if n_modes == 0 || n_modes > n {
            return Err(NossdyncError::InvalidParameter(
                "n_modes must be in 1..=dim",
            ));
        }
        let k_dense = k.to_dense();
        let m_dense = m.to_dense();
        let chol_m =
            Cholesky::new(m_dense).ok_or(NossdyncError::NotPositiveDefinite("mass matrix"))?;
        let l = chol_m.l();
        // Solve L * Y = K => Y = L^{-1} K, then L * Z = Y^T => Z = L^{-1} K L^{-T}
        let y = l
            .solve_lower_triangular(&k_dense)
            .ok_or(NossdyncError::NotPositiveDefinite("mass matrix"))?;
        let z = l
            .solve_lower_triangular(&y.transpose())
            .ok_or(NossdyncError::NotPositiveDefinite("mass matrix"))?;
        let z_sym = (&z + &z.transpose()) * 0.5;

        let eig = SymmetricEigen::new(z_sym);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));

        let mut eigenvalues = DVector::zeros(n_modes);
        let mut y_vecs = DMatrix::zeros(n, n_modes);
        for (idx, &orig) in order.iter().take(n_modes).enumerate() {
            eigenvalues[idx] = eig.eigenvalues[orig];
            y_vecs.set_column(idx, &eig.eigenvectors.column(orig));
        }

        // Back-transform phi = L^{-T} y
        let lt = l.transpose();
        let eigenvectors = lt
            .solve_upper_triangular(&y_vecs)
            .ok_or(NossdyncError::NotPositiveDefinite("mass matrix"))?;

        Ok(EigenSolution {
            eigenvalues,
            eigenvectors,
        })
    }
}

/// Shift-invert Lanczos generalized eigensolver backed by any `SparseSolverBackend`.
pub struct ShiftInvertLanczosSolver<'a, B: SparseSolverBackend> {
    pub backend: &'a B,
    pub max_subspace: Option<usize>,
    pub tol: f64,
}

impl<'a, B: SparseSolverBackend> ShiftInvertLanczosSolver<'a, B> {
    pub fn new(backend: &'a B) -> Self {
        Self {
            backend,
            max_subspace: None,
            tol: 1e-7,
        }
    }
}

impl<'a, B: SparseSolverBackend> GeneralizedEigensolver for ShiftInvertLanczosSolver<'a, B> {
    fn solve_smallest(
        &self,
        k: &CscMatrix,
        m: &CscMatrix,
        n_modes: usize,
        shift: f64,
    ) -> Result<EigenSolution, NossdyncError> {
        let n = k.nrows;
        if n_modes == 0 || n_modes > n {
            return Err(NossdyncError::InvalidParameter(
                "n_modes must be in 1..=dim",
            ));
        }
        if m.nrows != n || m.ncols != n || k.ncols != n {
            return Err(NossdyncError::DimensionMismatch(
                "K and M must be square with matching dimensions".to_string(),
            ));
        }

        // For small systems, direct dense eigenproblem is faster and handles arbitrary multiplicity.
        if n <= 64 {
            return DenseEigenSolver.solve_smallest(k, m, n_modes, shift);
        }

        let a_shift = if shift == 0.0 {
            k.clone()
        } else {
            k.add_scaled(1.0, m, -shift)?
        };
        let sym = if shift <= 0.0 {
            MatrixSymmetry::SymmetricPositiveDefinite
        } else {
            MatrixSymmetry::SymmetricIndefinite
        };
        let factor = self.backend.factorize(&a_shift, sym)?;

        let m_sub = self
            .max_subspace
            .unwrap_or_else(|| n.min((3 * n_modes + 16).max(32)));

        let mut q_basis: Vec<DVector<f64>> = Vec::with_capacity(m_sub);
        let mut mq_basis: Vec<DVector<f64>> = Vec::with_capacity(m_sub);
        let mut alphas: Vec<f64> = Vec::with_capacity(m_sub);
        let mut betas: Vec<f64> = Vec::with_capacity(m_sub);

        let mut v0 = DVector::from_fn(n, |i, _| 1.0 + 0.13 * ((i % 11) as f64));
        let mut mv0 = m.mul_vec(&v0);
        let nrm0 = v0.dot(&mv0).sqrt();
        if nrm0 <= 0.0 || !nrm0.is_finite() {
            return Err(NossdyncError::NotPositiveDefinite("mass matrix"));
        }
        v0 /= nrm0;
        mv0 /= nrm0;
        q_basis.push(v0);
        mq_basis.push(mv0);

        for j in 0..m_sub {
            let mut w = factor.solve_vec(&mq_basis[j])?;
            let mut mw = m.mul_vec(&w);

            let mut alpha_j = mq_basis[j].dot(&w);
            w.axpy(-alpha_j, &q_basis[j], 1.0);
            mw.axpy(-alpha_j, &mq_basis[j], 1.0);
            if j > 0 {
                let b_prev = betas[j - 1];
                w.axpy(-b_prev, &q_basis[j - 1], 1.0);
                mw.axpy(-b_prev, &mq_basis[j - 1], 1.0);
            }

            // Two-pass full M-reorthogonalization.
            for pass in 0..2 {
                for i in 0..=j {
                    let h = mq_basis[i].dot(&w);
                    if i == j && pass == 0 {
                        alpha_j += h;
                    }
                    w.axpy(-h, &q_basis[i], 1.0);
                    mw.axpy(-h, &mq_basis[i], 1.0);
                }
            }
            alphas.push(alpha_j);

            let m_norm_sq = w.dot(&mw);
            let beta_j = if m_norm_sq > 0.0 {
                m_norm_sq.sqrt()
            } else {
                0.0
            };

            if j + 1 < m_sub {
                if beta_j < 1e-13 {
                    if j + 1 >= n_modes {
                        break;
                    }
                    let mut seed = DVector::from_fn(n, |i, _| ((i + j + 3) % 17 + 1) as f64);
                    let mut mseed = m.mul_vec(&seed);
                    for _ in 0..2 {
                        for i in 0..=j {
                            let h = mq_basis[i].dot(&seed);
                            seed.axpy(-h, &q_basis[i], 1.0);
                            mseed.axpy(-h, &mq_basis[i], 1.0);
                        }
                    }
                    let sn = seed.dot(&mseed).max(0.0).sqrt();
                    if sn < 1e-13 {
                        break;
                    }
                    seed /= sn;
                    mseed /= sn;
                    betas.push(0.0);
                    q_basis.push(seed);
                    mq_basis.push(mseed);
                } else {
                    betas.push(beta_j);
                    q_basis.push(&w / beta_j);
                    mq_basis.push(&mw / beta_j);
                }
            }
        }

        let k_dim = alphas.len();
        let mut t_mat = DMatrix::zeros(k_dim, k_dim);
        for i in 0..k_dim {
            t_mat[(i, i)] = alphas[i];
            if i + 1 < k_dim {
                t_mat[(i, i + 1)] = betas[i];
                t_mat[(i + 1, i)] = betas[i];
            }
        }

        let eig = SymmetricEigen::new(t_mat);
        let mut candidates: Vec<(f64, usize)> = Vec::with_capacity(k_dim);
        for i in 0..k_dim {
            let mu = eig.eigenvalues[i];
            if mu.abs() > 1e-15 {
                let lambda = shift + 1.0 / mu;
                candidates.push((lambda, i));
            }
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

        if candidates.len() < n_modes {
            return Err(NossdyncError::EigensolverNotConverged {
                converged: candidates.len(),
                requested: n_modes,
                max_iter: m_sub,
            });
        }

        let mut eigenvalues = DVector::zeros(n_modes);
        let mut eigenvectors = DMatrix::zeros(n, n_modes);
        let mut converged = 0usize;

        for (mode_idx, &(lambda, col_idx)) in candidates.iter().take(n_modes).enumerate() {
            let s_vec = eig.eigenvectors.column(col_idx);
            let mut phi = DVector::zeros(n);
            for j in 0..k_dim {
                phi.axpy(s_vec[j], &q_basis[j], 1.0);
            }
            let m_phi = m.mul_vec(&phi);
            let m_nrm = phi.dot(&m_phi).max(0.0).sqrt();
            if m_nrm > 0.0 {
                phi /= m_nrm;
            }

            let k_phi = k.mul_vec(&phi);
            let m_phi_normed = &m_phi / m_nrm.max(1e-30);
            let res = (&k_phi - lambda * &m_phi_normed).norm();
            let scale = k_phi.norm() + lambda.abs() * m_phi_normed.norm() + 1.0;
            if res / scale <= self.tol {
                converged += 1;
            }

            eigenvalues[mode_idx] = lambda;
            eigenvectors.set_column(mode_idx, &phi);
        }

        if converged < n_modes {
            return Err(NossdyncError::EigensolverNotConverged {
                converged,
                requested: n_modes,
                max_iter: m_sub,
            });
        }

        Ok(EigenSolution {
            eigenvalues,
            eigenvectors,
        })
    }
}
