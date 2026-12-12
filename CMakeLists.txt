# strata-vision-radeon-igpu: Strata's image encoder on an AMD iGPU (llama.cpp mtmd + ggml Vulkan). See README.md.
#
# Default: llama.cpp (patched, see patches/) is built from source as part of this project, as static libraries:
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release [-DLLAMA_SRC=<llama.cpp tree>]
# Alternative: link an existing *shared* Vulkan build of the same llama.cpp tree:
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_SRC=<tree> -DLLAMA_BUILD=<its build dir>
cmake_minimum_required(VERSION 3.21)
project(strata_vision_radeon_igpu CXX C)
set(CMAKE_CXX_STANDARD 17)

set(LLAMA_SRC "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama.cpp" CACHE PATH "llama.cpp source tree (pinned commit + patches/ggml-vulkan-gcn.patch)")
set(LLAMA_BUILD "" CACHE PATH "optional: an existing shared-library Vulkan build of LLAMA_SRC (empty = build llama.cpp here, static)")

add_library(strata_prep STATIC strata_prep/gguf_lite.cpp strata_prep/vit_geometry.cpp strata_prep/image_prep.cpp strata_prep/image_resize.cpp)
target_include_directories(strata_prep PUBLIC strata_prep)
# as in Strata: no floating-point contraction in the resize (exact Pillow rounding)
set_source_files_properties(strata_prep/image_resize.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

add_executable(strata-vision-radeon-igpu src/strata_vision_radeon_igpu.cpp)

if (LLAMA_BUILD)
    target_include_directories(strata-vision-radeon-igpu PRIVATE ${LLAMA_SRC}/include ${LLAMA_SRC}/ggml/include ${LLAMA_SRC}/tools/mtmd)
    target_link_directories(strata-vision-radeon-igpu PRIVATE ${LLAMA_BUILD}/bin)
    target_link_libraries(strata-vision-radeon-igpu PRIVATE strata_prep mtmd llama ggml ggml-base)
    set_target_properties(strata-vision-radeon-igpu PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin" INSTALL_RPATH "${LLAMA_BUILD}/bin")
else()
    if (NOT EXISTS "${LLAMA_SRC}/CMakeLists.txt")
        message(FATAL_ERROR "llama.cpp not found in ${LLAMA_SRC}: fetch it first (README.md, \"Build from source\") or pass -DLLAMA_SRC=<tree>")
    endif()
    # only what the encoder needs: libllama (vocabulary), libmtmd, ggml with the Vulkan backend, all static
    set(BUILD_SHARED_LIBS OFF)
    set(GGML_VULKAN ON)
    set(GGML_OPENMP OFF)          # no libgomp dependency; the CPU backend is not on the hot path
    set(GGML_BACKEND_DL OFF)
    set(LLAMA_BUILD_COMMON OFF)
    set(LLAMA_BUILD_TOOLS OFF)
    set(LLAMA_BUILD_TESTS OFF)
    set(LLAMA_BUILD_EXAMPLES OFF)
    set(LLAMA_BUILD_SERVER OFF)
    set(LLAMA_BUILD_APP OFF)
    set(LLAMA_BUILD_MTMD ON)
    set(LLAMA_OPENSSL OFF)
    set(MTMD_VIDEO OFF CACHE BOOL "" FORCE)
    add_subdirectory(${LLAMA_SRC} llama.cpp EXCLUDE_FROM_ALL)
    target_link_libraries(strata-vision-radeon-igpu PRIVATE strata_prep mtmd llama ggml)
endif()

install(TARGETS strata-vision-radeon-igpu RUNTIME DESTINATION bin)
