# vision-igpu

Image encoder for [Strata](https://github.com/Niko1221/Strata) running on an AMD integrated GPU (Vega, Vulkan/RADV) instead of the CPU, using llama.cpp's `mtmd` and ggml-vulkan. Why: on a laptop with a small discrete GPU (here an 8 GB RTX 3070), every MB of VRAM goes to the language model and its expert cache. Running the vision tower on the dGPU would take ~1.5 GB of it (at 1024 tokens); running it on the CPU keeps VRAM free but is slow and competes with the model for CPU cores. The otherwise idle iGPU gives both: **no dGPU VRAM used** (it works from system RAM, ~1.3 GB, loaded only while images arrive) and **about 2× faster than the CPU** at 1024 image tokens.

It is a drop-in replacement for Strata's `strata-vision`: same command line, same line protocol, same `.sve` output, so Strata's server uses it without any change. Only the `"vision"` section of the Strata config points to it.

Measured on a Ryzen 7 5800H iGPU (Radeon Vega 8, RADV "RENOIR") with the Qwen4-35B-A3B vision tower: 1024 image tokens in ~7.8 s vs ~16.4 s for Strata's CPU encoder on 8 threads; embeddings match the CPU encoder (mean cosine 0.9999). Details below and in [NOTES.md](NOTES.md) (full technical log; French original in [NOTES.fr.md](NOTES.fr.md)).

- [Quick install (you already run Strata)](#quick-install-you-already-run-strata)
- [Build from source](#build-from-source)
- [Prepare the mmproj by hand](#prepare-the-mmproj-by-hand)
- [Point a Strata config at it](#point-a-strata-config-at-it)
- [Runtime flags and environment](#runtime-flags-and-environment)
- [Protocol](#protocol)
- [Benchmarks](#benchmarks)
- [Limits](#limits)

## Quick install (you already run Strata)

Requirements: Linux x86_64, an AMD APU with an integrated Radeon GPU driven by Mesa's RADV, glibc 2.38 or newer (Arch, Debian 13, Ubuntu 24.04, Fedora 39 or newer), Python 3, and a Strata config with a working `"vision"` section (the CPU `strata-vision` with the model's BF16 mmproj, as Strata's setup writes it). Only tested with the Qwen4-35B-A3B mmproj.

```sh
# 1. Vulkan runtime (pick your distro; vulkan-tools is optional)
sudo pacman -S --needed vulkan-icd-loader vulkan-radeon python git curl          # Arch
sudo apt install libvulkan1 mesa-vulkan-drivers python3-venv git curl            # Debian / Ubuntu
sudo dnf install vulkan-loader mesa-vulkan-drivers python3 git curl             # Fedora

# 2. the scripts
git clone https://github.com/aenglebert/vision-igpu && cd vision-igpu

# 3. check the iGPU, download the release binary, convert the mmproj, test one encode, print the config section
./install.sh --config /path/to/strata-<model>.json

# 4. write that section into the config (a backup is made first), then restart Strata
./install.sh --config /path/to/strata-<model>.json --apply
```

What `install.sh` does: checks for `libvulkan.so.1` and the RADV driver file, downloads the release tarball and checks its SHA-256, runs `strata-vision-radeon-igpu --list-devices` (it must report an integrated GPU), reads `mmproj` and `model` from the config's `"vision"` section, converts the mmproj to F16 with padded FFN (in a private Python venv with `numpy` and `gguf` from PyPI), encodes a generated test picture, and prints the new `"vision"` section. Everything goes to `~/.local/share/vision-igpu` (`--dir` to change it). Without `--apply` the config is not touched. Other options: `--mmproj`, `--model`, `--budget N` (image tokens, default 1024), `--binary <path>` (use a binary you built). Run `./install.sh --help` for the list.

**Check that it works.** After the restart, send a picture to Strata. While it is being read, `pgrep -af strata-vision-radeon-igpu` shows the encoder, and `nvidia-smi` (if you have an NVIDIA card) shows no new process. The reader is started with the first picture and stopped after 10 minutes without one.

**Roll back.** `./install.sh --config /path/to/strata-<model>.json --restore` puts back the copy saved as `<config>.before-vision-igpu`; restart Strata.

## Build from source

Tested on Arch Linux (GCC 16.2, CMake 4.5, Mesa 26.3), from a fresh clone, following exactly these steps. The build takes about 5 minutes (most of it is ggml-vulkan's shaders).

### Packages

| | Arch | Debian 13 / Ubuntu 24.04+ |
| --- | --- | --- |
| compiler, git | `base-devel git` | `build-essential git` |
| CMake (3.21+), Ninja | `cmake ninja` | `cmake ninja-build` |
| Vulkan headers and loader | `vulkan-headers vulkan-icd-loader` | `libvulkan-dev` |
| GLSL compiler (`glslc`) | `shaderc` | `glslc` |
| SPIRV-Headers | `spirv-headers` | `spirv-headers` |
| RADV driver (runtime) | `vulkan-radeon` | `mesa-vulkan-drivers` |
| mmproj conversion | `python python-numpy` + `pip install gguf` | `python3 python3-numpy python3-venv` + `pip install gguf` |

If your distribution has no SPIRV-Headers package (or you cannot install one), build them into the project folder, no root needed:

```sh
git clone --depth 1 --branch vulkan-sdk-1.4.335.0 https://github.com/KhronosGroup/SPIRV-Headers deps/SPIRV-Headers
cmake -S deps/SPIRV-Headers -B deps/SPIRV-Headers/build -DSPIRV_HEADERS_ENABLE_TESTS=OFF -DSPIRV_HEADERS_ENABLE_INSTALL=ON \
      -DCMAKE_INSTALL_PREFIX="$PWD/deps/prefix"
cmake --install deps/SPIRV-Headers/build
# then add -DCMAKE_PREFIX_PATH="$PWD/deps/prefix" to the first cmake command below
```

### Steps

llama.cpp is pinned to commit `65c9b1582451bc2033101a7459b2263ff57fd407` (8 December 2026, "ggml-cpu : round the chunk size up to an even number when MUL_MAT nrc=2 (#33541)") and patched with `patches/ggml-vulkan-gcn.patch` (two environment-variable hooks in ggml-vulkan, see [Runtime flags](#runtime-flags-and-environment)). The project builds llama.cpp, ggml and mtmd itself, as static libraries.

```sh
git clone https://github.com/aenglebert/vision-igpu && cd vision-igpu

git init -q deps/llama.cpp
git -C deps/llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp 65c9b1582451bc2033101a7459b2263ff57fd407
git -C deps/llama.cpp checkout -q FETCH_HEAD
git -C deps/llama.cpp apply ../../patches/ggml-vulkan-gcn.patch

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target strata-vision-radeon-igpu

./build/strata-vision-radeon-igpu --list-devices      # must end with "OK integrated GPU usable: ..."
```

The result, `build/strata-vision-radeon-igpu`, depends only on `libvulkan.so.1`, `libstdc++`, `libgcc_s`, `libm` and `libc`. `-DLLAMA_SRC=<path>` uses a llama.cpp tree elsewhere; `-DLLAMA_BUILD=<dir>` links an existing shared-library Vulkan build of that tree instead of building it. `outils/build_release.sh` makes the portable release tarball (static libstdc++, no source paths, stripped, `-DGGML_NATIVE=OFF` with AVX2).

## Prepare the mmproj by hand

`install.sh` does this for you. The encoder reads the same mmproj GGUF as Strata (the model's BF16 `mmproj`), but two lossless transformations make it faster on the iGPU:

```sh
python3 -m venv .venv && .venv/bin/pip install numpy gguf
# 1. BF16 -> F16: Renoir has no BF16 instructions (~410 GFLOPS in BF16 vs ~1,000-1,400 in F16). Max |w| is 1.19, so F16 loses nothing useful.
.venv/bin/python outils/mmproj_f16.py /path/to/mmproj-BF16.gguf mmproj-F16.gguf
# 2. pad the vision FFN width (4304 for Qwen4-35B-A3B) with zeros to a multiple of 128: output bit-identical, ffn_down ~650 -> ~1,080 GFLOPS
.venv/bin/python outils/mmproj_pad_ffn.py mmproj-F16.gguf mmproj-F16-ffpad.gguf
```

The padded file is only for this encoder; keep the original for Strata's other readers. Both scripts also work with `PYTHONPATH=deps/llama.cpp/gguf-py` instead of `pip install gguf`; with `gguf` 0.19.0 from PyPI the result was byte-identical to the one made with llama.cpp's `gguf-py`.

## Point a Strata config at it

Replace the `"vision"` section of your `strata-<model>.json` (keep the `"model"` your config already has: the text model GGUF, from which only the vocabulary is read):

```json
"vision": {
  "exe": "/abs/path/strata-vision-radeon-igpu",
  "mmproj": "/abs/path/mmproj-F16-ffpad.gguf",
  "model": "/abs/path/<text model>.gguf",
  "gpu": false,
  "max_tokens": 1024,
  "elastic": true,
  "elastic_idle_s": 600
}
```

- `"gpu": false` is deliberate: for Strata's server this is then a "CPU" reader, so the engine is asked for no VRAM. The program picks the iGPU itself.
- `"elastic": true`: started with the first picture, stopped after `elastic_idle_s` seconds without one (gives back ~1.3 GiB of RAM), and started again at the next picture if it died (see the GPU reset in [Limits](#limits)).
- `"max_tokens"`: the image token budget (300, 1024 and 1600 were measured; time grows faster than linearly).
- The section's `"env"` key can carry the environment variables below, if you want them visible in the config.

This was tested with a Strata checkout from early December 2026 (`serve/server.py`'s `Vision` class: start, encode, idle stop, restart after the process died). `prod/appliquer.py` and `prod/retour.sh` are the author's own scripts for the same change (French, paths from `local.env`); `install.sh --apply` / `--restore` is the generic version.

## Runtime flags and environment

```
strata-vision-radeon-igpu --mmproj <mmproj.gguf> --model <text model .gguf> [--max-tokens N] [--min-tokens N] [--threads N]
                 [--vk-device N | --cpu] [--flash-attn auto|on|off] [--prec defaut|mm|tout|fa16] [--no-warmup] [--quiet]
strata-vision-radeon-igpu --list-devices
```

- `--max-tokens N`: image token budget; a picture that would exceed N + N/8 tokens is refused, like `strata-vision`.
- `--prec`: `tout` (default) forces F32 accumulation for matrix products and attention; `mm` only for matrix products; `defaut` leaves ggml's choice (F16 accumulation on Vega: inaccurate, see Limits); `fa16` keeps F32 for matrix products and F16 for attention (~4 % faster, about twice the error, not the default).
- `--vk-device N`: pick another Vulkan device (still refused if it is not an integrated GPU); `--cpu`: run the same graph on ggml's CPU backend (for comparisons).
- `--gpu`, `--tower X` and `--threads N` are accepted for compatibility with Strata's server (`--threads` only affects the CPU part).
- `--quiet`: only warnings and errors on stderr. stdout is reserved for the protocol.

Environment (the program sets these defaults itself; set them to override):

| variable | default | effect |
| --- | --- | --- |
| `VK_DRIVER_FILES` | the RADV ICD file (`/usr/share/vulkan/icd.d/radeon_icd*.json`) | only RADV is loaded, so the NVIDIA driver is never opened; `STRATA_VK_ICD` picks another ICD file |
| `GGML_VK_MAX_NODES_PER_SUBMIT` | `1` | one ggml node per Vulkan submit (see the GPU reset in Limits) |
| `GGML_VK_FA_SCALAR` | `0,32,0,0,0` | patched ggml-vulkan: flash-attention blocks of 32 K/V columns (`Br,Bc,row_split,wg,d_split,staging`, 0 = keep) |
| `GGML_VK_AMD_MM_L` | `1` | patched ggml-vulkan: allow 128×128 matrix tiles on AMD GPUs without cooperative matrices |
| `STRATA_VIT_PROF` | unset | prints preprocessing and tower time per picture on stderr |

## Protocol

Same as Strata's `strata-vision` (`tools/vision/own/own_reader.h` in Strata):

- On start: `READY <n_embd> mtmd` on stdout (or `ERR ...`).
- Then one command per line on stdin: `ENC <image path> <output path>` → `OK <n> <nx> <ny> <ms>` or `ERR ...`; `QUIT` ends.
  `ERR cannot read the image ...` makes Strata convert the picture to PNG and retry.
- Output file `.sve`: int32 header `{0x31455653 ('SVE1'), n, nx, ny, n_embd}`, then float32 `[n][n_embd]`; row i is at x = i % nx, y = i / nx on the grid after the 2×2 merge (1 token = 32×32 pixels). No image start/end tokens; the engine adds them and computes the M-RoPE positions from nx, ny.
- Pixel preprocessing is Strata's own code (`strata_prep/`: stb_image, Qwen2-VL smart resize, Pillow-exact bicubic, centred padding), so the encoder sees exactly the picture Strata's CPU encoder sees. Only the vision tower (ViT + merger) runs in ggml.
- Exit code 4 when the tower fails (for example a lost Vulkan context): an elastic Strata reader is restarted at the next picture.

## Benchmarks

Machine: Ryzen 7 5800H (8 cores / 16 threads), Radeon Vega 8 iGPU (gfx90c, 8 CU, 2.0 GHz), DDR4-3200 dual channel, Mesa 26.3.1, Linux 6.18. Model: Qwen4-35B-A3B vision tower (27 layers, width 1152, full attention). Pictures: synthetic test images from `outils/images_test.py` (gradients, patterns, text, fake invoices and screenshots): 12 at budget 300, 6 at 1024 and 1600. Time = protocol time per picture (preprocessing + tower + writing the file), median, load time excluded (~0.8 s). The CPU reference is Strata's own `strata-vision` (its own tower, BF16 mmproj) with `--threads 8`; 16 threads were slower (3,481 / 19,924 / 33,931 ms) because of SMT and the language model running on the same cores. The iGPU runs `strata-vision-radeon-igpu` with the F16, FFN-padded mmproj and the defaults above.

| budget (tokens) | CPU, 8 threads | iGPU | speed-up |
| --- | ---: | ---: | ---: |
| 300 (~280) | 2,344 ms | 1,462 ms | 1.6× |
| 1024 (~990) | 16,434 ms | 7,853 ms | 2.1× |
| 1600 (~1,530) | 34,532 ms | 15,426 ms | 2.2× |

Equivalence against the CPU encoder (`outils/banc.py compare`): same token count and grid for every picture; mean cosine per token 0.99998 / 0.99993 / 0.99993 at 300 / 1024 / 1600, worst single token 0.9967 / 0.9126 / 0.955, largest relative error 1.7–2.3 %. The remaining gap comes from llama.cpp's mtmd graph itself (ggml on the CPU shows the same order of gap against Strata's tower), not from the iGPU.

Memory: the iGPU encoder uses ~1.34 GiB of GTT (system RAM mapped for the GPU) plus 140–290 MiB of RSS; the CPU encoder 0.9–1.25 GiB of RSS. No dGPU VRAM in either case.

Profile at 1024 tokens: attention is ~50 % of the GPU time and runs at ~25 % of the FP32 peak (ggml's generic scalar shader); matrix products reach ~55 % of the peak. A GCN-specific attention shader could maybe save another ~25 %; not done. Raw per-picture data is in [mesures.jsonl](mesures.jsonl) (some keys were measured again later, so medians recomputed from it can differ by a few percent from the table, which is the one recorded in NOTES.md); the full analysis, the profile and the rejected trials are in [NOTES.md](NOTES.md).

## Limits

- **AMD iGPU with RADV only.** Tested on one machine: Ryzen 7 5800H (Vega 8, Renoir). Other GCN/RDNA iGPUs should work but are untested; the GCN tuning (`GGML_VK_FA_SCALAR`, `GGML_VK_AMD_MM_L`) may not be optimal there. AMDVLK, Intel and NVIDIA drivers are not loaded.
- **Refuses discrete GPUs** by design: a device that Vulkan does not report as integrated, or any NVIDIA device, makes it exit with `ERR refused: ...`.
- **F32 accumulation is required.** Without it (`--prec defaut`), ggml-vulkan accumulates F16 products in F16 on GPUs without matrix units: mean cosine 0.989, worst token 0.22 against the CPU encoder. The default forces F32 accumulation, which caps the iGPU at its FP32 peak (2.05 TFLOPS here).
- **One iGPU reset was seen.** At budget 1600 with ggml's default Vulkan submits, the kernel logged one `ring comp_1.1.0 timeout` and reset the iGPU (it also drives the display; the desktop session survived). Mitigation: one node per submit (`GGML_VK_MAX_NODES_PER_SUBMIT=1`, the default here, ~8 % slower), no reset since in several dozen encodes at 1024/1600; if the context is lost anyway the encoder exits with code 4 and an elastic Strata reader restarts it at the next picture. The cause was not established, so the risk is reduced, not excluded.
- **It still shares memory bandwidth with the language model.** While a picture is encoded in a loop, Strata's generation throughput dropped by 39–46 % with the iGPU encoder and by 50 % with the CPU encoder (noisy, 3 requests), but the iGPU finishes in half the time.
- Only the Qwen4-35B-A3B mmproj (projector `qwen3vl_merger`) was tested. The prebuilt binary is Linux x86_64 with AVX2 and needs glibc 2.38 or newer. It was built on Arch and also run in an Ubuntu 24.04 container (glibc 2.39, Ubuntu's own Mesa) on the same iGPU: same token grid, minimum per-token cosine 0.99984 against the Arch run on one test picture.
- Related upstream work: Strata [PR #6069](https://github.com/Niko1221/Strata/pull/6069) proposes a Vulkan reader for Intel iGPUs on Windows, built inside Strata and named `strata-vision-vk`. This encoder was named `strata-vision-vk` in v0.1.0 and is `strata-vision-radeon-igpu` since v0.2.0, so the two never clash (that PR's server also passes `--flash-attn off` to any reader named `strata-vision-vk`, which would slow this one down).

## Repository

- `src/strata_vision_radeon_igpu.cpp` — the encoder; `strata_prep/` — Strata's pixel preprocessing (MIT, copied from Strata).
- `patches/ggml-vulkan-gcn.patch` — the ggml-vulkan patch.
- `install.sh` — quick install; `outils/strata_config.py` — reads / writes the Strata config section.
- `outils/` — benchmark (`banc.py`), test-image generator, mmproj conversion, release build. Machine paths for the benchmark go in `local.env` (copy `local.env.exemple`).
- `prod/` — the author's scripts to switch his Strata config and back.

Licence: MIT (see `LICENSE`, third-party notices in `THIRD_PARTY.md`).
