// Minimal dense float32 tensor and the linear algebra the interpretability tools need.
#pragma once

#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace tfi {

using Shape = std::vector<int64_t>;

std::string shape_str(const Shape& s);
int64_t shape_numel(const Shape& s);  // the product, multiplied in order; std::overflow_error if it overflows int64

// Row-major float32 tensor that owns its data. Copies are deep.
struct Tensor {
    Shape shape;
    std::vector<float> data;

    Tensor() = default;
    explicit Tensor(Shape s, float fill = 0.f);
    Tensor(Shape s, std::vector<float> d);

    int64_t numel() const { return std::ssize(data); }
    int64_t dim() const { return std::ssize(shape); }
    int64_t size(int64_t i) const;  // negative i counts from the end
    bool empty() const { return data.empty(); }
    float* ptr() { return data.data(); }
    const float* ptr() const { return data.data(); }
    // Row i of the last dimension (the leading dimensions taken as one), as a view of the data. Only on a tensor that
    // outlives the view: on a temporary it would dangle, so that overload is deleted (take tfi::row(t, i) instead).
    std::span<float> row_view(int64_t i) & {
        const int64_t w = shape.empty() ? 1 : shape.back();
        return {data.data() + i * w, static_cast<size_t>(w)};
    }
    std::span<const float> row_view(int64_t i) const& {
        const int64_t w = shape.empty() ? 1 : shape.back();
        return {data.data() + i * w, static_cast<size_t>(w)};
    }
    void row_view(int64_t i) const&& = delete;

    float& at(std::initializer_list<int64_t> idx);
    float at(std::initializer_list<int64_t> idx) const;
    // Same data with a new shape (one dim may be -1). Copies the data; called on an rvalue
    // (a temporary, or std::move(t)) it takes over the buffer instead.
    Tensor reshape(Shape s) const&;
    Tensor reshape(Shape s) &&;
};

// Gives t's memory back to the engine instead of freeing it (t is left empty): later captures of the same size
// (run_with_cache, a store, run_batch) take it, its pages already mapped, so a loop that caches activations again and
// again skips the page faults of fresh memory and the cost of freeing it. The engine keeps up to the setting
// memory.capture_pool_bytes of such memory (tfi/settings.h), freeing the least recently given back beyond it.
void recycle(Tensor&& t);

// C(m,n) = A(m,k) @ B(k,n), or A(m,k) @ B(n,k)^T when transpose_b is set. 2-D only.
Tensor matmul(const Tensor& A, const Tensor& B, bool transpose_b = false);
// y = x @ W^T + b with PyTorch Linear layout W(out, in); x is (..., in).
Tensor linear(const Tensor& x, const Tensor& W, const Tensor* b = nullptr);
Tensor transpose2d(const Tensor& A);

Tensor add(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor scale(const Tensor& a, float s);
void add_(Tensor& a, const Tensor& b);

Tensor rows(const Tensor& A, int64_t begin, int64_t end);  // A[begin:end] of a 2-D tensor
Tensor cols(const Tensor& A, int64_t begin, int64_t end);  // A[:, begin:end] of a 2-D tensor
Tensor row(const Tensor& A, int64_t i);                    // A[i] as 1-D

float dot(std::span<const float> a, std::span<const float> b);  // over a; b at least as long
float frobenius(const Tensor& a);
float max_abs_diff(const Tensor& a, const Tensor& b);
float max_abs(const Tensor& a);

void softmax_(std::span<float> v);
float log_softmax_at(std::span<const float> v, int64_t idx);
// Up to k indices, largest first. Lower indices win ties, including among NaNs, which come last.
// k must be nonnegative.
std::vector<int64_t> topk(std::span<const float> v, int64_t k);
int64_t rank_of(std::span<const float> v, int64_t idx);  // Number of strictly larger values.

}  // namespace tfi
