BUILD_DIR ?= build
TARGET    = $(BUILD_DIR)/su2_sim

.PHONY: all test debug sanitize clean

all:
	cmake -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=Release -DSU2_ENABLE_NATIVE=ON
	cmake --build $(BUILD_DIR) -j

test: all
	ctest --test-dir $(BUILD_DIR) --output-on-failure

debug:
	cmake -S . -B $(BUILD_DIR)-debug -DCMAKE_BUILD_TYPE=Debug
	cmake --build $(BUILD_DIR)-debug -j
	ctest --test-dir $(BUILD_DIR)-debug --output-on-failure

sanitize:
	cmake -S . -B $(BUILD_DIR)-san -DCMAKE_BUILD_TYPE=Debug -DSU2_ENABLE_SANITIZERS=ON
	cmake --build $(BUILD_DIR)-san -j
	ctest --test-dir $(BUILD_DIR)-san --output-on-failure

clean:
	rm -rf $(BUILD_DIR) $(BUILD_DIR)-debug $(BUILD_DIR)-san su2_sim
