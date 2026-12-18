#include "tfi/tensor.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/gemm.h"
#include "support/half.h"
#include "support/parallel.h"
#include "support/vmath.h"

#ifdef TFI_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace tfi {

std::string shape_str(const Shape& s) {
    std::ostringstream o;
    o << "(";
    for (size_t i = 0; i < s.size(); ++i) o << (i ? ", " : "") << s[i];
    o << ")";
    return o.str();
}

int64_t shape_numel(const Shape& s) {
    int64_t n = 1;
    for (int64_t d : s)
        if (__builtin_mul_overflow(n, d, &n))
            throw std::overflow_error(std::format("shape {} has too many elements", shape_str(s)));
    return n;
}

Tensor::Tensor(Shape s, float fill) : shape(std::move(s)), data(shape_numel(shape), fill) {}

Tensor::Tensor(Shape s, std::vector<float> d) : shape(std::move(s)), data(std::move(d)) {
    if (shape_numel(shape) != numel())
        throw std::invalid_argument(
            std::format("tensor data size {} does not match shape {}", numel(), shape_str(shape)));
}

int64_t Tensor::size(int64_t i) const {
    if (i < 0) i += dim();
    if (i < 0 || i >= dim()) throw std::out_of_range(std::format("dim {} for shape {}", i, shape_str(shape)));
    return shape[i];
}

static int64_t flat_index(const Shape& shape, std::initializer_list<int64_t> idx) {
    if (std::ssize(idx) != std::ssize(shape))
        throw std::out_of_range("index rank does not match shape " + shape_str(shape));
    int64_t flat = 0, d = 0;
    for (int64_t i : idx) {
        if (i < 0 || i >= shape[d]) throw std::out_of_range("index out of range for shape " + shape_str(shape));
        flat = flat * shape[d] + i;
        ++d;
    }
    return flat;
}

float& Tensor::at(std::initializer_list<int64_t> idx) { return data[flat_index(shape, idx)]; }
float Tensor::at(std::initializer_list<int64_t> idx) const { return data[flat_index(shape, idx)]; }

// Resolve a -1 in `to` and check it holds the same number of elements as `from`.
static Shape reshape_target(const Shape& from, Shape to) {
    const int64_t n = shape_numel(from);
    int64_t known = 1, infer = -1;
    for (size_t i = 0; i < to.size(); ++i) {
        if (to[i] == -1) infer = static_cast<int64_t>(i);
        else known *= to[i];
    }
    if (infer >= 0) to[infer] = known ? n / known : 0;
    if (shape_numel(to) != n)
        throw std::invalid_argument(std::format("cannot reshape {} to {}", shape_str(from), shape_str(to)));
    return to;
}

Tensor Tensor::reshape(Shape s) const& { return Tensor(reshape_target(shape, std::move(s)), data); }

Tensor Tensor::reshape(Shape s) && {
    Shape target = reshape_target(shape, std::move(s));  // before `data` is moved out
    return Tensor(std::move(target), std::move(data));
}

namespace detail {

void gemm(bool trans_b, int64_t m, int64_t n, int64_t k, const float* A, int64_t lda, const float* B, int64_t ldb,
          float* C, int64_t ldc, bool accumulate) {
#ifdef TFI_USE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans, (int)m, (int)n, (int)k, 1.0f, A,
                (int)lda, B, (int)ldb, accumulate ? 1.0f : 0.0f, C, (int)ldc);
#else
    if (trans_b) {
        for (int64_t i = 0; i < m; ++i)
            for (int64_t j = 0; j < n; ++j)
                C[i * ldc + j] =
                    (accumulate ? C[i * ldc + j] : 0.f) + dot(std::span(A + i * lda, k), std::span(B + j * ldb, k));
    } else {
        for (int64_t i = 0; i < m; ++i) {
            float* c = C + i * ldc;
            if (!accumulate) std::fill_n(c, n, 0.f);
            for (int64_t p = 0; p < k; ++p) {
                const float a = A[i * lda + p];
                const float* b = B + p * ldb;
                for (int64_t j = 0; j < n; ++j) c[j] += a * b[j];
            }
        }
    }
#endif
}

void gemm_half(bool trans_b, int64_t m, int64_t n, int64_t k, const float* A, const uint16_t* B, float* C) {
    if (!m || !n || !k) return;
    const int64_t rows = trans_b ? n : k, width = trans_b ? k : n;
    constexpr int64_t budget = int64_t(1) << 24;  // 64 MiB of float32 scratch per caller
    int64_t block = std::min(rows, std::max<int64_t>(1, budget / width));
    int64_t count = 1 + (rows - 1) / block, stride = block * width, workers = 1;
#if defined(TFI_USE_ACCELERATE) && defined(__aarch64__)
    // With B transposed each worker can convert and immediately multiply independent output
    // columns. Accelerate sums a single column differently. Keep existing singleton blocks
    // and fold tails shorter than half a tile into the preceding tile to avoid creating one.
    if (trans_b && m >= 17 && m <= 512 && n >= 1024 && k >= 1024 && n % block != 1) {
        constexpr int64_t tile = 128;
        const int64_t tiles = (n + tile / 2) / tile;
        const int64_t space = std::max(tile, n - (tiles - 1) * tile) * k;
        const int64_t limit = std::min<int64_t>({num_threads(), 8, budget / space});
        if (limit > 1) {
            block = tile;
            count = tiles;
            stride = space;
            workers = limit;
        }
    }
#endif
    thread_local std::vector<float> scratch;
    if (std::ssize(scratch) < workers * stride) scratch.resize(workers * stride);
    float* data = scratch.data();
    std::atomic<int64_t> next{0};
    auto work = [&](int64_t worker) noexcept {
        float* w = data + worker * stride;
        for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < count;) {
            const int64_t j = i * block, size = i + 1 == count ? rows - j : block;
            auto convert = [&](int64_t a, int64_t b) {
                halves_to_floats(B + (j + a) * width, w + a * width, (b - a) * width);
            };
            if (workers == 1) run_row_chunks(size, width, convert);
            else convert(0, size);
            if (trans_b) {
                gemm(true, m, size, k, A, k, w, k, C + j, n);
            } else {
                // Blocks split the reduction. Accumulate in order on one worker.
                gemm(false, m, n, size, A + j, k, w, n, C, n, /*accumulate=*/j > 0);
            }
        }
    };
    if (workers == 1) return work(0);  // Leave the caller's BLAS threading policy alone.
#if defined(TFI_USE_ACCELERATE) && defined(__aarch64__)
    auto run = [&](int64_t worker) noexcept {
        const auto previous = BLASGetThreading();
        const bool restore = previous != BLAS_THREADING_SINGLE_THREADED &&
                             BLASSetThreading(BLAS_THREADING_SINGLE_THREADED) == 0;
        work(worker);
        if (restore) BLASSetThreading(previous);
    };
    // Keep long vocabulary projections off the dispatch queue used by short multiplies.
    if (n >= 32768) parallel_for(workers, run);
    else side_by_side(workers, std::move(run));
#endif
}

void gemm_abt(int64_t m, int64_t n, int64_t k, const double* a, const double* b, double* c, bool accumulate) {
#ifdef TFI_USE_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)n, (int)k, 1., a, (int)k, b, (int)k,
                accumulate ? 1. : 0., c, (int)n);
#else
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j) {
            double sum = accumulate ? c[i * n + j] : 0.;
            for (int64_t p = 0; p < k; ++p) sum += a[i * k + p] * b[j * k + p];
            c[i * n + j] = sum;
        }
#endif
}

bool gemm_prefers_batches() {
#ifdef TFI_USE_ACCELERATE
    return true;
#else
    return false;
#endif
}

bool symmetric_eigen(int64_t n, float* a, float* w) {
    if (n <= 0) return true;
#ifdef TFI_USE_ACCELERATE
    __LAPACK_int N = static_cast<__LAPACK_int>(n), lda = N, info = 0, lwork = -1, liwork = -1, iwork_size = 0;
    float work_size = 0;
    const char jobz = 'V', uplo = 'U';
    ssyevd_(&jobz, &uplo, &N, a, &lda, w, &work_size, &lwork, &iwork_size, &liwork, &info);
    lwork = static_cast<__LAPACK_int>(work_size);
    liwork = iwork_size;
    std::vector<float> work(static_cast<size_t>(std::max<__LAPACK_int>(lwork, 1)));
    std::vector<__LAPACK_int> iwork(static_cast<size_t>(std::max<__LAPACK_int>(liwork, 1)));
    ssyevd_(&jobz, &uplo, &N, a, &lda, w, work.data(), &lwork, iwork.data(), &liwork, &info);
    return info == 0;
#else
    // Cyclic Jacobi rotations in double precision: A = V diag(w) V^T.
    const auto idx = [n](int64_t i, int64_t j) { return static_cast<size_t>(j * n + i); };  // column-major
    std::vector<double> A(static_cast<size_t>(n * n)), V(static_cast<size_t>(n * n), 0.0);
    for (int64_t j = 0; j < n; ++j) {
        for (int64_t i = 0; i <= j; ++i) A[idx(i, j)] = A[idx(j, i)] = a[idx(i, j)];
        V[idx(j, j)] = 1.0;
    }
    bool converged = false;
    for (int sweep = 0; sweep < 100 && !converged; ++sweep) {
        double off = 0, diag = 0;
        for (int64_t j = 0; j < n; ++j) {
            diag += A[idx(j, j)] * A[idx(j, j)];
            for (int64_t i = 0; i < j; ++i) off += A[idx(i, j)] * A[idx(i, j)];
        }
        if (off <= 1e-30 * diag || off == 0) {
            converged = true;
            break;
        }
        for (int64_t p = 0; p < n - 1; ++p)
            for (int64_t q = p + 1; q < n; ++q) {
                const double apq = A[idx(p, q)];
                if (apq == 0) continue;
                const double theta = (A[idx(q, q)] - A[idx(p, p)]) / (2 * apq);
                const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1));
                const double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int64_t k = 0; k < n; ++k) {  // A <- A J: columns p and q
                    const double akp = A[idx(k, p)], akq = A[idx(k, q)];
                    A[idx(k, p)] = c * akp - s * akq;
                    A[idx(k, q)] = s * akp + c * akq;
                }
                for (int64_t k = 0; k < n; ++k) {  // ... then A <- J^T A
                    const double apk = A[idx(p, k)], aqk = A[idx(q, k)];
                    A[idx(p, k)] = c * apk - s * aqk;
                    A[idx(q, k)] = s * apk + c * aqk;
                }
                for (int64_t k = 0; k < n; ++k) {  // V <- V J
                    const double vkp = V[idx(k, p)], vkq = V[idx(k, q)];
                    V[idx(k, p)] = c * vkp - s * vkq;
                    V[idx(k, q)] = s * vkp + c * vkq;
                }
            }
    }
    if (!converged) return false;
    std::vector<int64_t> order(static_cast<size_t>(n));
    std::iota(order.begin(), order.end(), int64_t{0});
    std::ranges::stable_sort(order, {}, [&](int64_t j) { return A[idx(j, j)]; });
    for (int64_t j = 0; j < n; ++j) {
        const int64_t src = order[static_cast<size_t>(j)];
        w[j] = static_cast<float>(A[idx(src, src)]);
        for (int64_t i = 0; i < n; ++i) a[idx(i, j)] = static_cast<float>(V[idx(i, src)]);
    }
    return true;
#endif
}

}  // namespace detail

// C(m,n) = A(m,k) @ op(B), op(B) = B(k,n) or B(n,k)^T, all contiguous.
static void gemm(bool trans_b, int64_t m, int64_t n, int64_t k, const float* A, const float* B, float* C) {
    detail::gemm(trans_b, m, n, k, A, k, B, trans_b ? k : n, C, n);
}

Tensor matmul(const Tensor& A, const Tensor& B, bool transpose_b) {
    if (A.dim() != 2 || B.dim() != 2) throw std::invalid_argument("matmul expects 2-D tensors");
    const int64_t m = A.shape[0], k = A.shape[1];
    const int64_t kb = transpose_b ? B.shape[1] : B.shape[0];
    const int64_t n = transpose_b ? B.shape[0] : B.shape[1];
    if (k != kb)
        throw std::invalid_argument(std::format("matmul shape mismatch {} @ {}{}", shape_str(A.shape),
                                                shape_str(B.shape), (transpose_b ? "^T" : "")));
    Tensor C({m, n});
    if (m && n) gemm(transpose_b, m, n, k, A.ptr(), B.ptr(), C.ptr());
    return C;
}

Tensor linear(const Tensor& x, const Tensor& W, const Tensor* b) {
    if (W.dim() != 2) throw std::invalid_argument("linear weight must be 2-D");
    const int64_t in = W.shape[1], out = W.shape[0];
    if (x.size(-1) != in)
        throw std::invalid_argument(
            std::format("linear: input {} vs weight {}", shape_str(x.shape), shape_str(W.shape)));
    // Treat x as (rows, in) and write straight into a tensor of the final shape: no copies.
    Shape s(x.shape.begin(), x.shape.end() - 1);  // x has at least one dim: x.size(-1) checked it
    s.push_back(out);
    Tensor y(std::move(s));
    const int64_t n_rows = in ? x.numel() / in : 0;
    if (n_rows && out) gemm(/*trans_b=*/true, n_rows, out, in, x.ptr(), W.ptr(), y.ptr());
    if (b) {
        for (int64_t r = 0; r < n_rows; ++r)
            for (int64_t j = 0; j < out; ++j) y.data[r * out + j] += b->data[j];
    }
    return y;
}

Tensor transpose2d(const Tensor& A) {
    if (A.dim() != 2) throw std::invalid_argument("transpose2d expects 2-D");
    const int64_t m = A.shape[0], n = A.shape[1];
    Tensor T({n, m});
    for (int64_t i = 0; i < m; ++i)
        for (int64_t j = 0; j < n; ++j) T.data[j * m + i] = A.data[i * n + j];
    return T;
}

static void check_same(const Tensor& a, const Tensor& b, const char* op) {
    if (a.shape != b.shape)
        throw std::invalid_argument(std::format("{}: shape {} vs {}", op, shape_str(a.shape), shape_str(b.shape)));
}

Tensor add(const Tensor& a, const Tensor& b) {
    Tensor r = a;
    add_(r, b);
    return r;
}

Tensor sub(const Tensor& a, const Tensor& b) {
    check_same(a, b, "sub");
    Tensor r = a;
    for (int64_t i = 0; i < r.numel(); ++i) r.data[i] -= b.data[i];
    return r;
}

Tensor mul(const Tensor& a, const Tensor& b) {
    check_same(a, b, "mul");
    Tensor r = a;
    for (int64_t i = 0; i < r.numel(); ++i) r.data[i] *= b.data[i];
    return r;
}

Tensor scale(const Tensor& a, float s) {
    Tensor r = a;
    for (float& v : r.data) v *= s;
    return r;
}

void add_(Tensor& a, const Tensor& b) {
    check_same(a, b, "add");
    for (int64_t i = 0; i < a.numel(); ++i) a.data[i] += b.data[i];
}

Tensor rows(const Tensor& A, int64_t begin, int64_t end) {
    if (A.dim() != 2 || begin < 0 || end > A.shape[0] || begin > end) throw std::out_of_range("rows: bad range");
    const int64_t n = A.shape[1];
    return Tensor({end - begin, n}, std::vector<float>(A.data.begin() + begin * n, A.data.begin() + end * n));
}

Tensor cols(const Tensor& A, int64_t begin, int64_t end) {
    if (A.dim() != 2 || begin < 0 || end > A.shape[1] || begin > end) throw std::out_of_range("cols: bad range");
    const int64_t m = A.shape[0], n = A.shape[1], w = end - begin;
    Tensor C({m, w});
    for (int64_t i = 0; i < m; ++i) std::copy(A.ptr() + i * n + begin, A.ptr() + i * n + end, C.ptr() + i * w);
    return C;
}

Tensor row(const Tensor& A, int64_t i) {
    Tensor r = rows(A, i, i + 1);
    r.shape = {r.shape[1]};
    return r;
}

float dot(std::span<const float> a, std::span<const float> b) {
    float s = 0.f;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

float frobenius(const Tensor& a) {
    double s = 0;
    for (float v : a.data) s += double(v) * v;
    return static_cast<float>(std::sqrt(s));
}

float max_abs_diff(const Tensor& a, const Tensor& b) {
    check_same(a, b, "max_abs_diff");
    float m = 0.f;
    for (int64_t i = 0; i < a.numel(); ++i) {
        const float x = a.data[i], y = b.data[i];
        // NaN never matches anything (std::max would silently drop it); equal infinities match.
        if (std::isnan(x) || std::isnan(y)) return std::numeric_limits<float>::quiet_NaN();
        if (std::isinf(x) && x == y) continue;
        m = std::max(m, std::fabs(x - y));
    }
    return m;
}

float max_abs(const Tensor& a) {
    float m = 0.f;
    for (float v : a.data) m = std::max(m, std::fabs(v));
    return m;
}

void softmax_(std::span<float> v) { vm::softmax(v); }

float log_softmax_at(std::span<const float> v, int64_t idx) {
    float mx = -std::numeric_limits<float>::infinity();
    for (float x : v) mx = std::max(mx, x);
    double sum = 0;
    for (float x : v) sum += std::exp(double(x - mx));
    return v[static_cast<size_t>(idx)] - mx - static_cast<float>(std::log(sum));
}

std::vector<int64_t> topk(std::span<const float> v, int64_t k) {
    if (k < 0) throw std::invalid_argument("topk: k must be nonnegative");
    const int64_t n = std::ssize(v);
    k = std::min(k, n);
    if (!k) return {};
    auto better = [&](int64_t a, int64_t b) {
        const float x = v[a], y = v[b];
        if (std::isnan(y)) return !std::isnan(x) || a < b;
        return x == y ? a < b : x > y;
    };

    // Seed from both ends so ascending and descending inputs start with the correct cutoff.
    // Keep the best k of up to 2k indices. Only the kth needs to be in place during the scan.
    const int64_t tail = std::max(k, n - k);
    std::vector<int64_t> idx(k + (n - tail));
    std::iota(idx.begin(), idx.begin() + k, int64_t{0});
    std::iota(idx.begin() + k, idx.end(), tail);
    auto trim = [&] {
        if (std::ssize(idx) <= k) return;
        std::nth_element(idx.begin(), idx.begin() + k - 1, idx.end(), better);
        idx.resize(k);
    };
    trim();
    constexpr int64_t block = 64;
    for (int64_t first = k; first < tail; first += block) {
        const int64_t end = std::min(first + block, tail);
        const int64_t cutoff = idx[k - 1];
        const float score = v[cutoff];
        if (end - first == block) {
            // Vectorizable block test. The cutoff lies outside this block, so a tie wins
            // everywhere or nowhere. Inspect unordered comparisons in the scalar loop.
            int rejected = 0;
            for (int64_t j = 0; j < block; ++j)
                rejected += first < cutoff ? v[first + j] < score : v[first + j] <= score;
            if (rejected == block) continue;
        }
        for (int64_t i = first; i < end; ++i) {
            if (!better(i, idx[k - 1])) continue;
            idx.push_back(i);
            if (std::ssize(idx) == 2 * k) trim();
        }
    }
    trim();
    std::sort(idx.begin(), idx.end(), better);
    return idx;
}

int64_t rank_of(std::span<const float> v, int64_t idx) {
    const float x = v[static_cast<size_t>(idx)];
    return std::ranges::count_if(v, [x](float y) { return y > x; });
}

}  // namespace tfi
