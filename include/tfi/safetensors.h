// Reader and writer for safetensors files. Read: F32, F16, BF16 converted to float32; I64 kept as integers.
// Tensors whose
// name starts with "__padding" are skipped: writers (indranet_hf) use them to start each matrix on a
// page boundary, so that a memory-mapped file's matrices can be used in place.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tfi/tensor.h"

namespace tfi {

struct IntTensor {
    Shape shape;
    std::vector<int64_t> data;
};

struct SafeTensors {
    std::map<std::string, Tensor> tensors;
    std::map<std::string, IntTensor> int_tensors;
    std::map<std::string, std::string> metadata;
};

SafeTensors load_safetensors(const std::string& path);
// Only the header's string metadata (no tensor is read).
std::map<std::string, std::string> read_safetensors_metadata(const std::string& path);
// The same, but each float tensor goes to `take` as soon as it is read, instead of into
// SafeTensors::tensors: a caller that converts tensors (e.g. to fp16) never holds them all as float32.
using TensorSink = std::function<void(const std::string& name, Tensor&& t)>;
// A float tensor (F32, F16 or BF16) before it is read: read(offset, n, dst) copies bytes
// [offset, offset + n) of its data, as stored (little-endian), any part, any number of times. The file
// is memory-mapped when it can be: then `mapped` points at the tensor's bytes in the mapping, which
// `mapping` keeps alive (and which stays valid even if the file is deleted), so a caller can use them
// in place; otherwise mapped is nullptr.
struct RawTensor {
    std::string dtype;
    Shape shape;
    uint64_t bytes = 0;
    std::function<void(uint64_t offset, uint64_t n, void* dst)> read;
    const void* mapped = nullptr;
    std::shared_ptr<const void> mapping;
};
// Called first for each float tensor: returning true means it read the tensor itself (e.g. straight
// into its own storage, converting as it goes), and the tensor goes nowhere else.
using RawSink = std::function<bool(const std::string& name, const RawTensor& t)>;
SafeTensors load_safetensors(const std::string& path, const TensorSink& take, const RawSink& take_raw = nullptr);

// A tensor to write: its values as stored (little-endian), dtype "F32" or "F16".
struct TensorOut {
    std::string name, dtype;
    Shape shape;
    const void* data = nullptr;
};
// Write a safetensors file: next to `path` under a temporary name, renamed to `path` only once complete, so a
// failure part way leaves an existing file as it was. Throws std::runtime_error.
void save_safetensors(const std::string& path, const std::vector<TensorOut>& tensors,
                      const std::map<std::string, std::string>& metadata);

}  // namespace tfi
