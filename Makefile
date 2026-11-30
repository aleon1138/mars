# Thin wrapper around CMake. CMakeLists.txt is the real build driver.
#
#   make                 Build, and put marslib*.so at the source root. The
#                        GPU kernels are built in when nvcc and an NVIDIA GPU
#                        are both detected (USE_CUDA=AUTO). Otherwise the
#                        build is CPU-only.
#   NOCUDA=1 make        CPU-only build, with no probe.
#   make cuda            GPU build. The GPU kernels are required, and the
#                        configure fails without nvcc.
#   make test            Build, then run the C++ unit tests (and the CUDA
#                        tests if built), then pytest.
#   make configure-cuda  Reconfigure with the GPU kernels required. No build.
#   make format          Run astyle on all .h/.cc files.
#   make clean           Remove build/ and the built .so.
#
# The configure step makes the CUDA decision and caches it in build/. So run
# `make clean` before you switch between a CPU-only and a GPU build. A wheel
# makes the same AUTO decision with `pip install .`. To force the decision,
# use `NOCUDA=1 pip install .` or `pip install . -C cmake.define.USE_CUDA=ON`
# (see README.md).
#
# For memchecks, configure by hand:
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug \
#         -DCMAKE_CXX_FLAGS="-O0 -g -fsanitize=address"

BUILD_DIR ?= build

.PHONY: all cuda configure configure-cuda test format clean

all: configure
	cmake --build $(BUILD_DIR) --parallel

configure: $(BUILD_DIR)/CMakeCache.txt

$(BUILD_DIR)/CMakeCache.txt:
	cmake -S . -B $(BUILD_DIR) -DBUILD_TESTING=ON

# One-shot GPU build: reconfigure with CUDA, then build.
cuda: configure-cuda
	cmake --build $(BUILD_DIR) --parallel

# Required CUDA build: the GPU kernels go into marslib.so, and test_cuda gets
# built. The configure fails if nvcc is missing. This target only
# *reconfigures*. `make cuda` (or a later `make`) does the build. The target
# reuses the existing build dir. So run `make clean` first to switch a CPU
# build over, and again to switch back to CPU-only.
configure-cuda:
	cmake -S . -B $(BUILD_DIR) -DBUILD_TESTING=ON -DUSE_CUDA=ON

# test_cuda exists only in a CUDA configure (auto-detected, or `make cuda`).
# Run it when it is there. If no GPU is visible, the binary skips every case
# with GTEST_SKIP.
test: all
	$(BUILD_DIR)/unittest
	@if [ -x $(BUILD_DIR)/test_cuda ]; then \
		$(BUILD_DIR)/test_cuda; \
	else \
		echo "[make test] $(BUILD_DIR)/test_cuda not built - skipping CUDA tests"; \
	fi
	python3 -m pytest tests/ -v

format:
	astyle -A4 -S -z2 -n -j *.h *.cc

clean:
	rm -rf $(BUILD_DIR) __pycache__/ mars.egg-info/ dist marslib*.so .ruff_cache .pytest_cache
