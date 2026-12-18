// The linear algebra the CPU's passes are built on (Accelerate's BLAS and LAPACK on macOS,
// portable loops elsewhere). Internal.
#pragma once

#include <cstdint>

namespace tfi {
class Weight;
struct Tensor;
}  // namespace tfi

namespace tfi::detail {

// C(m,n) = A(m,k) @ op(B) with row strides lda/ldb/ldc; op(B) = B (k,n) or, with trans_b, B(n,k)^T.
// With accumulate, C += A @ op(B).
void gemm(bool trans_b, int64_t m, int64_t n, int64_t k, const float* A, int64_t lda, const float* B, int64_t ldb,
          float* C, int64_t ldc, bool accumulate = false);

// As above with contiguous matrices and fp16 B. Convert blocks of B and multiply in float32.
void gemm_half(bool trans_b, int64_t m, int64_t n, int64_t k, const float* A, const uint16_t* B, float* C);

// C(m,n) = A(m,k) @ B(n,k)^T in double precision, contiguous rows.
void gemm_abt(int64_t m, int64_t n, int64_t k, const double* a, const double* b, double* c, bool accumulate);

// The matrix-multiply path of linear(), even for a small chunk of a larger product.
Tensor linear_gemm(const Tensor& x, const Weight& w);

// Whether gemm runs faster per row on more rows (a BLAS does; the portable loops don't), so passes are
// worth stacking into batches of rows.
bool gemm_prefers_batches();

// The eigen-decomposition of a symmetric (n, n) matrix `a` (column-major; only its upper triangle is
// read): the eigenvalues into w (n of them, ascending), the eigenvectors over `a` as its columns.
// False if it failed to converge.
bool symmetric_eigen(int64_t n, float* a, float* w);

}  // namespace tfi::detail
