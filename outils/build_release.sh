#!/bin/sh
# Builds the portable release tarball (Linux x86_64): llama.cpp/ggml/mtmd linked statically, libstdc++/libgcc static,
# dynamic only to libvulkan, libm and libc (glibc 2.38+, see outils/glibc_compat.h); no source paths (-ffile-prefix-map), stripped.
# Run from the repository root after fetching and patching deps/llama.cpp (README.md, "Build from source").
#   sh outils/build_release.sh <version> [extra cmake args, e.g. -DCMAKE_PREFIX_PATH=$PWD/deps/prefix]
set -eu
V=${1:?version}; shift
B=build-release
NAME=strata-vision-radeon-igpu-$V-linux-x86_64
MAP="-ffile-prefix-map=$PWD=. -include $PWD/outils/glibc_compat.h"
cmake -S . -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON \
    "-DCMAKE_C_FLAGS=$MAP" "-DCMAKE_CXX_FLAGS=$MAP" \
    "-DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++ -static-libgcc -s" "$@"
cmake --build $B --target strata-vision-radeon-igpu
rm -rf "$B/$NAME" && mkdir "$B/$NAME"
cp $B/strata-vision-radeon-igpu LICENSE THIRD_PARTY.md "$B/$NAME/"
tar -C $B --owner=0 --group=0 --numeric-owner --sort=name -czf "$B/$NAME.tar.gz" "$NAME"
(cd $B && sha256sum "$NAME.tar.gz" > SHA256SUMS)
echo "== ldd"; ldd $B/strata-vision-radeon-igpu
echo "== highest glibc symbol version"; objdump -T $B/strata-vision-radeon-igpu | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -n 1
echo "== $B/$NAME.tar.gz"; cat $B/SHA256SUMS
