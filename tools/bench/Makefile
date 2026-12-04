# The benchmark and the tuner. Build the engine first (make in the repo root), then: make -C tools/bench
ROOT := ../..
BUILD := $(ROOT)/build
CXX ?= c++
CXXFLAGS := -O2 -std=c++20 -Wall -Wextra -I$(ROOT)/include -pthread
LDLIBS :=
ifeq ($(shell uname),Darwin)
CXXFLAGS += -DTFI_USE_ACCELERATE -DACCELERATE_NEW_LAPACK
LDLIBS += -framework Accelerate -framework Metal -framework MetalPerformanceShaders -framework Foundation
endif

all: $(BUILD)/tfi_bench $(BUILD)/tfi_tune

# tfi_bench: times the engine's main workloads on a model (bench.cpp)
$(BUILD)/tfi_bench: bench.cpp $(BUILD)/libtfi.a
	$(CXX) $(CXXFLAGS) $< $(BUILD)/libtfi.a $(LDLIBS) -o $@

# tfi_tune: searches the placement thresholds and batch sizes with tfi_bench and writes the fastest to the user's
# config file (tune.cpp)
$(BUILD)/tfi_tune: tune.cpp $(BUILD)/libtfi.a
	$(CXX) $(CXXFLAGS) $< $(BUILD)/libtfi.a $(LDLIBS) -o $@

.PHONY: all
