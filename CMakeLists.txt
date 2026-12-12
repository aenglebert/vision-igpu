# strata-vision-vk : le lecteur d'images de Strata sur l'iGPU AMD (llama.cpp/mtmd + ggml Vulkan)
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_SRC=<arbre llama.cpp> -DLLAMA_BUILD=<build Vulkan de cet arbre>
cmake_minimum_required(VERSION 3.21)
project(strata_vision_vk CXX)
set(CMAKE_CXX_STANDARD 17)
# copie locale de llama.cpp src-latest 65c9b15 + patches/ggml-vulkan-gcn.patch (le dépôt llama.cpp n'est jamais modifié)
set(LLAMA_SRC "${CMAKE_CURRENT_SOURCE_DIR}/deps/llama-src" CACHE PATH "sources llama.cpp")
set(LLAMA_BUILD "${CMAKE_CURRENT_SOURCE_DIR}/build-llama-vk-patch" CACHE PATH "build Vulkan (bibliothèques partagées)")

add_library(strata_prep STATIC strata_prep/gguf_lite.cpp strata_prep/vit_geometry.cpp strata_prep/image_prep.cpp strata_prep/image_resize.cpp)
target_include_directories(strata_prep PUBLIC strata_prep)
# comme Strata : pas de contraction flottante dans le redimensionnement (arrondis exacts Pillow)
set_source_files_properties(strata_prep/image_resize.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

add_executable(strata-vision-vk src/strata_vision_vk.cpp)
target_include_directories(strata-vision-vk PRIVATE ${LLAMA_SRC}/include ${LLAMA_SRC}/ggml/include ${LLAMA_SRC}/tools/mtmd)
target_link_directories(strata-vision-vk PRIVATE ${LLAMA_BUILD}/bin)
target_link_libraries(strata-vision-vk PRIVATE strata_prep mtmd llama ggml ggml-base)
set_target_properties(strata-vision-vk PROPERTIES BUILD_RPATH "${LLAMA_BUILD}/bin" INSTALL_RPATH "${LLAMA_BUILD}/bin")
