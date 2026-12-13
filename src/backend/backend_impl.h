// The side of the backend interface (backend.h) that only backends see: what a backend implements behind
// Gpu::Seq and Gpu::Batch, the settings it reads and the counters it adds to. Internal.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "backend/backend.h"

namespace tfi {
namespace detail {

// A Seq's slots and its run: Seq records the operations (backend-neutral) and hands them over in run().
struct Gpu::SeqBackend {
    virtual ~SeqBackend() = default;
    virtual float* reserve(int slot, int64_t floats) = 0;  // as Seq::reserve
    virtual float* data(int slot) = 0;                     // as Seq::data
    virtual void bind(int slot, const Buffer& buffer, bool writable) = 0;
    // Run `ops` as Seq::run describes, then clear them.
    virtual void run(std::vector<Seq::Op>& ops, bool fp16) = 0;
};

// A Batch as its methods describe (backend.h).
struct Gpu::BatchBackend {
    virtual ~BatchBackend() = default;
    virtual int buffer(int64_t count, bool fp16) = 0;
    virtual float* floats(int buf) = 0;
    virtual uint16_t* halves(int buf) = 0;
    virtual int weight(const Weight& W, bool fp16) = 0;
    virtual bool is_fp16(int buf) = 0;
    virtual void release(int buf) = 0;
    virtual void matmul(Batch::Mat A, Batch::Mat B, Batch::Mat C, int64_t m, int64_t n, int64_t k, bool trans_b) = 0;
    virtual void block_sumsq(Batch::Mat C, int64_t rows, int64_t cols, int64_t bm, int64_t bn, int out,
                             int64_t out_offset) = 0;
    virtual void row_argmax(Batch::Mat C, int64_t rows, int64_t n, int out, int64_t out_offset) = 0;
    virtual void to_half(int src, int dst, int64_t n) = 0;
    virtual bool overflowed() = 0;
    virtual void end_group() = 0;
    virtual void run() = 0;
};

// The settings backends read (set_gpu_attention_tensor, set_gpu_half_outputs).
bool gpu_attention_tensor_on();
bool gpu_half_outputs_on();
// The counters behind Seq::split_counts and Seq::half_output_counts.
void count_split(int64_t chunks);
void count_half_output(bool f32_skipped);

// The backends built into the library, each made by its own file; null when it has no device.
std::unique_ptr<Gpu> make_metal_gpu();  // backend/metal/metal.mm (macOS)

}  // namespace detail
}  // namespace tfi
