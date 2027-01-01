# mantissa
#
# Storage type (see include/config.h; default is bfloat16):
#   DTYPE=0 float32 | 1 fp16 | 2 bfloat16 | 3 tekin32 | 4 tekin8 | 5 fp8_e5m2 | 6 fp4_e2m1
#
#   make test             build + run tests            (default dtype = bfloat16)
#   make DTYPE=4 bench     build + run benchmark with tekin8
#   make example / mlp     C perceptron / mixed-MLP demos
#   make dist              shared library for the Python binding
#   make clean

CC      := cc
DTYPE   ?= 2
# -O3 + fast FP contraction lets tk_dot fold multiply-add into FMA and vectorize.
# Add `march=native` locally for full SIMD width; kept off by default for portable builds.
CFLAGS  := -O3 -funroll-loops -ffp-contract=fast -fno-math-errno -Wall -Wextra -std=c11 \
           -Iinclude -DTK_DTYPE=$(DTYPE) -fvisibility=hidden -pthread
LDFLAGS := -lm -pthread

# Extra flags for one run, e.g. `make EXTRA=-Werror test` or
# `make EXTRA="-fsanitize=address,undefined -g" testconv`.
EXTRA   ?=
CFLAGS  += $(EXTRA)

# The gradient checks always run at float32, whatever DTYPE says.
F32FLAGS = $(filter-out -DTK_DTYPE=%,$(CFLAGS)) -DTK_DTYPE=0

# Optional link-time optimization: `make LTO=1 bench`. Off by default so the
# portable build stays reproducible; -flto moves inlining and vectorization to
# link time, which also means compile-time -Rpass reports go quiet under it --
# hence the -flto filter in the vecreport target below.
LTO ?= 0
ifeq ($(LTO),1)
    CFLAGS  += -flto
    LDFLAGS += -flto
endif

SRC     := src/dtypes.c src/activations.c src/ops.c src/loss.c src/backprop.c src/pool.c src/conv.c src/sme.c src/rnn.c src/int8.c
BUILD   := build

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
    LIBEXT := dylib
else
    LIBEXT := so
endif

.PHONY: test testbp testconv testedge testrnn testint8 testsimd testpool lib dist example mlp train evolve bench benchbp benchconv vecreport clean

test: $(SRC) tests/test_dtypes.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $(BUILD)/test_dtypes $^ $(LDFLAGS)
	@./$(BUILD)/test_dtypes

lib: $(SRC)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -DTK_BUILD_DLL -fPIC -shared -o $(BUILD)/libmantissa.$(LIBEXT) $^ $(LDFLAGS)
	@echo "built $(BUILD)/libmantissa.$(LIBEXT)  (dtype=$(DTYPE))"

# Prebuilt, committed shared library so the Python binding works without a
# toolchain. The same command emits libmantissa.dll on Windows and .so on Linux.
dist: $(SRC)
	@mkdir -p dist
	$(CC) $(CFLAGS) -DTK_BUILD_DLL -fPIC -shared -o dist/libmantissa.$(LIBEXT) $^ $(LDFLAGS)
	@echo "built dist/libmantissa.$(LIBEXT)  (dtype=$(DTYPE))"

example: $(SRC) examples/perceptron_example.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $(BUILD)/perceptron_example $^ $(LDFLAGS)
	@./$(BUILD)/perceptron_example

mlp: $(SRC) examples/mlp_example.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $(BUILD)/mlp_example $^ $(LDFLAGS)
	@./$(BUILD)/mlp_example

train: $(SRC) examples/train_xor.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $(BUILD)/train_xor $^ $(LDFLAGS)
	@./$(BUILD)/train_xor

# Gradient-free training spike: `make evolve` runs the GA arm, `make evolve
# ARGS=grad` the gradient arm from the same binary, scored by the same
# yardstick. A feasibility spike, not a supported training path -- the file
# header explains why its loss ratio does not generalize.
evolve: $(SRC) examples/neuroevolve_xor.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $(BUILD)/neuroevolve_xor $^ $(LDFLAGS)
	@./$(BUILD)/neuroevolve_xor $(ARGS)

# Gradient check always runs at float32 (finite differences need precision).
testbp: $(SRC) tests/test_backprop.c
	@mkdir -p $(BUILD)
	$(CC) $(F32FLAGS) -o $(BUILD)/test_backprop $^ $(LDFLAGS)
	@./$(BUILD)/test_backprop

# Conv/pool/dense-batch/softmax gradient checks (float32, like testbp).
testconv: $(SRC) tests/test_conv.c
	@mkdir -p $(BUILD)
	$(CC) $(F32FLAGS) -o $(BUILD)/test_conv $^ $(LDFLAGS)
	@./$(BUILD)/test_conv

# Vectorised narrow reads vs the scalar reads, bit-for-bit. Runs over the
# storage types that have a NEON loader; DTYPE selects which. Links the normal
# source list: the loaders come from src/internal/dtype_load.h, so this no
# longer has to include (and therefore exclude) ops.c itself.
testsimd: $(SRC) tests/test_simd.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $(BUILD)/test_simd $^ $(LDFLAGS)
	@./$(BUILD)/test_simd

# CNN primitive contract / edge cases: out_dim table, 1x1-conv==dense,
# softmax-xent corners, degenerate dense shapes, whole-input pool, fixed-thread
# determinism (float32, like testconv). Run once under MANTISSA_THREADS=1 and
# once at the default pool width: test_thread_determinism's repeat-call check
# is a no-op proof at T=1 and only exercises the multi-worker dK/db/dX
# reduction at T>1, so both invocations are needed for the comment in
# tests/test_edges.c ("runs under both...") to actually be true.
testedge: $(SRC) tests/test_edges.c
	@mkdir -p $(BUILD)
	$(CC) $(F32FLAGS) -Isrc -o $(BUILD)/test_edges $^ $(LDFLAGS)
	@MANTISSA_THREADS=1 ./$(BUILD)/test_edges
	@./$(BUILD)/test_edges

# The recurrence and the embedding gradient against float64 references.
testint8: $(SRC) tests/test_int8.c
	@mkdir -p $(BUILD)
	$(CC) $(F32FLAGS) -o $(BUILD)/test_int8 $^ $(LDFLAGS)
	@./$(BUILD)/test_int8

testrnn: $(SRC) tests/test_rnn.c
	@mkdir -p $(BUILD)
	$(CC) $(F32FLAGS) -o $(BUILD)/test_rnn $^ $(LDFLAGS)
	@./$(BUILD)/test_rnn

# Thread pool on its own. pthread_create is routed through a wrapper in the test
# so it can refuse to start threads.
testpool: src/pool.c tests/test_pool.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Isrc -Dpthread_create=tk_test_pthread_create -c -o $(BUILD)/pool_test.o src/pool.c
	$(CC) $(CFLAGS) -Isrc -o $(BUILD)/test_pool tests/test_pool.c $(BUILD)/pool_test.o $(LDFLAGS)
	@MANTISSA_THREADS=8 ./$(BUILD)/test_pool

bench: $(SRC) bench/benchmark.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $(BUILD)/benchmark $^ $(LDFLAGS)
	@./$(BUILD)/benchmark

benchbp: $(SRC) bench/bench_backprop.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $(BUILD)/bench_backprop $^ $(LDFLAGS)
	@./$(BUILD)/bench_backprop

# Conv bench: LeNet-5 + VGG-block shapes; run serial then threaded (the pool
# reads MANTISSA_THREADS once at creation, so each mode is its own process).
benchconv: $(SRC) bench/bench_conv.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $(BUILD)/bench_conv $^ $(LDFLAGS)
	@MANTISSA_THREADS=1 ./$(BUILD)/bench_conv
	@./$(BUILD)/bench_conv

# Data-layout / cache harness (SIMD tail, padding, alignment, residency).
benchlayout: $(SRC) bench/bench_layout.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $(BUILD)/bench_layout $^ $(LDFLAGS)
	@./$(BUILD)/bench_layout

# Thread-pool scaling harness. benchscale builds the standard binary;
# benchscale-cross forces TK_MT_MIN_WORK=1 so threading always engages, to map
# the serial-vs-threaded crossover. Drive thread count via MANTISSA_THREADS.
benchscale: $(SRC) bench/bench_scaling.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $(BUILD)/bench_scaling $^ $(LDFLAGS)

benchscale-cross: $(SRC) bench/bench_scaling.c
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Isrc -DTK_MT_MIN_WORK=1 -o $(BUILD)/bench_scaling_cross $^ $(LDFLAGS)

# Per-file, per-dtype record of which loops clang vectorized and which it
# refused, with the reason. Compile-only, so it is cheap and cannot affect a
# build. Storage dtype changes the answer -- the narrow reads are what the
# loaders expand into -- so every dtype is swept, not just the default.
#
# Read the summary, not the raw files: most "loop not vectorized" remarks here
# are hand-written NEON intrinsic loops or `-funroll-loops` scalar tails, where
# the remark is expected and means nothing. docs/DESIGN.md ("Reading the
# vectorizer report") carries the triage and the four sites that are real.
VECDTYPES := 0 1 2 3 4 5 6
VECFLAGS  := -Rpass=loop-vectorize -Rpass-missed=loop-vectorize \
             -Rpass-analysis=loop-vectorize
vecreport:
	@mkdir -p $(BUILD)/vecreport
	@for d in $(VECDTYPES); do \
	    for f in $(SRC); do \
	        b=`basename $$f .c`; \
	        $(CC) $(filter-out -flto -DTK_DTYPE=$(DTYPE),$(CFLAGS)) -DTK_DTYPE=$$d \
	              $(VECFLAGS) -c $$f -o /dev/null \
	              2> $(BUILD)/vecreport/$$b.d$$d.txt; \
	    done; \
	done
	@printf '%-14s %s\n' file 'dtype: vectorized/refused'
	@for f in $(SRC); do \
	    b=`basename $$f .c`; printf '%-14s' $$b; \
	    for d in $(VECDTYPES); do \
	        v=`grep -c 'remark: vectorized loop' $(BUILD)/vecreport/$$b.d$$d.txt`; \
	        m=`grep -c 'loop not vectorized:' $(BUILD)/vecreport/$$b.d$$d.txt`; \
	        printf ' %s:%s/%s' $$d $$v $$m; \
	    done; printf '\n'; \
	done
	@echo "raw remarks in $(BUILD)/vecreport/ -- triage in docs/DESIGN.md"

# Profile-guided optimization, three passes: instrument, run, rebuild against
# the profile. `make pgo` leaves build/benchmark_pgo next to a plain
# build/benchmark so the two can be compared directly.
#
# The benchmark suite is the profile workload. That is the honest choice only
# because it is also where the published numbers come from -- a profile
# gathered on one set of shapes and applied to another is the standard way PGO
# produces regressions rather than gains, so PGO stays opt-in and is never
# folded into the default build. Pass DTYPE through as usual.
PROF     := $(BUILD)/pgo
PROFDATA := $(if $(filter Darwin,$(UNAME_S)),xcrun llvm-profdata,llvm-profdata)

.PHONY: pgo
pgo: $(SRC) bench/benchmark.c
	@rm -rf $(PROF)
	@mkdir -p $(PROF)
	$(CC) $(CFLAGS) -fprofile-generate=$(PROF) -o $(BUILD)/benchmark_gen \
	      $(SRC) bench/benchmark.c $(LDFLAGS) -fprofile-generate=$(PROF)
	@echo "--- profiling run (output suppressed) ---"
	@LLVM_PROFILE_FILE=$(PROF)/%p.profraw ./$(BUILD)/benchmark_gen > /dev/null
	@$(PROFDATA) merge -output=$(PROF)/bench.profdata $(PROF)/*.profraw
	$(CC) $(CFLAGS) -fprofile-use=$(PROF)/bench.profdata \
	      -o $(BUILD)/benchmark_pgo $(SRC) bench/benchmark.c $(LDFLAGS)
	@echo "built $(BUILD)/benchmark_pgo  (dtype=$(DTYPE), profile from $(PROF))"

clean:
	rm -rf $(BUILD)
