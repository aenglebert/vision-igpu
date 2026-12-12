# Strata's image encoder on the AMD iGPU (Renoir, Vulkan RADV)

English translation of the working log `NOTES.fr.md` (the French original is the reference). The build commands
in this log are the ones used at the time (shared llama.cpp build next to the project); for building today, follow
`README.md`.

Status on 11/12/2026 (evening): **works, equivalent, ~2.1–2.3× faster than the CPU at 1024–1600 tokens after optimisation
(another −9 %, see "AMD optimisation"). Not wired into production.**

## The strata-vision contract (what server.py expects)

- Launch: `exe --mmproj M --model T [--gpu] [--threads N] --max-tokens B [--min-tokens m]`, cwd = the server's working folder.
- stdout: `READY <n_embd> <reader>` (or `ERR ...`), then per line `ENC <image> <output>` → `OK <n> <nx> <ny> <ms>` or `ERR ...`; `QUIT`.
  `ERR cannot read the image` makes the server convert the picture to PNG and try again. Everything else goes to stderr (log).
- `.sve` file: int32 `{0x31455653 'SVE1', n, nx, ny, n_embd}` then float32 `[n][n_embd]`; row i at x = i % nx, y = i / nx
  on the grid after the 2×2 merge (1 token = 32×32 px). No image start/end tokens in the file; the M-RoPE positions are
  computed by the engine from nx, ny (`GENI` line).
- A picture above budget + 1/8 is refused (`ERR the picture became ...`).

## strata-vision-radeon-igpu (src/strata_vision_radeon_igpu.cpp)

- Pixel preprocessing = Strata's (strata_prep/, copied from strata-0228: stb_image, smart_resize, exact Pillow bicubic,
  centred padding); mtmd receives the picture already at its size (its own rescale is then a copy; checked through the token count).
- Tower = mtmd (llama.cpp src-latest 65c9b15, projector `qwen3vl_merger` recognised) on ggml Vulkan. Since 11/12 evening:
  **local copy** `deps/llama-src` (clone of src-latest) + `patches/ggml-vulkan-gcn.patch`, build `build-llama-vk-patch/`
  (SPIRV-Headers local in deps/, the llama.cpp repository itself is not modified). The original unpatched build `build-llama-vulkan/` stays
  for comparison (`LD_LIBRARY_PATH=build-llama-vulkan/bin`).
- Only the vocabulary of the text model (`vocab_only`; mtmd surrounds the image with `<|vision_start|>`/`<|vision_end|>`).
- The RTX is never touched: only the RADV ICD is loaded (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json`), any non-integrated GPU is refused.
- **F32 accumulators forced** (scheduler evaluation callback → `ggml_prec_set_acc(F32)` on MUL_MAT / FLASH_ATTN_EXT):
  without it, ggml Vulkan accumulates in F16 on Vega (no matrix units) → mean cosine 0.989, min 0.22.
- **F16 mmproj** (`outils/mmproj_f16.py`, modeles/): BF16 on Renoir = ~410 GFLOPS, F16 = ~1,000–1,400. Conversion without useful loss
  (max |w| 1.19; 0.4 % of the weights become F16 subnormals). Strata's CPU tower reads this file too.
- **F16 mmproj with FFN 4352** (`outils/mmproj_pad_ffn.py` → `modeles/mmproj-Qwen4-35B-A3B-Vision-F16-ff4352.gguf`, the one used by the iGPU reader):
  FFN width 4304 padded with zeros (zero ffn_up rows + biases, GELU(0)=0, zero ffn_down columns). Output
  bit-identical; ffn_down goes from the unaligned variant (~650 GFLOPS) to ~1,080.
- **1 node per Vulkan submit** (`GGML_VK_MAX_NODES_PER_SUBMIT=1`, the program's default): see "Incident".
- Exit code 4 if the tower fails (Vulkan context lost): the server restarts the reader at the next picture (elastic section).

Build (as done at the time):
```
git clone <llama.cpp checkout> deps/llama-src && git -C deps/llama-src checkout 65c9b15 \
  && git -C deps/llama-src apply ../../patches/ggml-vulkan-gcn.patch
cmake -S deps/llama-src -B build-llama-vk-patch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$PWD/deps/prefix -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_HTML=OFF -DLLAMA_CURL=OFF
ninja -C build-llama-vk-patch mtmd llama ggml-vulkan          # ~5 min (shaders)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_SRC=$PWD/deps/llama-src -DLLAMA_BUILD=$PWD/build-llama-vk-patch && ninja -C build
PYTHONPATH=<llama.cpp>/gguf-py python3 outils/mmproj_f16.py <BF16 mmproj> modeles/mmproj-Qwen4-35B-A3B-Vision-F16.gguf
PYTHONPATH=<llama.cpp>/gguf-py python3 outils/mmproj_pad_ffn.py modeles/mmproj-Qwen4-35B-A3B-Vision-F16.gguf \
  modeles/mmproj-Qwen4-35B-A3B-Vision-F16-ff4352.gguf
```
(`/usr/bin/cmake`: the one in ~/.local/bin is broken on this machine.)

## Measurements (outils/banc.py, mesures.jsonl) — medians, ms per picture, load time separate (~0.8–1.6 s)

| budget | CPU 8 threads (prod) | CPU 16 threads | iGPU F16 | iGPU gain / CPU 8 |
|---|---|---|---|---|
| 300 (~284 tokens) | 2,344 | 3,481 | 1,715 | ×1.4 |
| 1024 (~997) | 16,434 | 19,924 | 9,142 | ×1.8 |
| 1600 (~1,521) | 34,532 | 33,931 | 17,532 | ×2.0 |

After optimisation (reader `vk16opt`, mesa 26.3.1): 1,462 / 7,853 / 15,426 ms, i.e. ×1.6 / ×2.1 / ×2.2 against the 8-thread CPU
(details and A/B in "AMD optimisation").

- 16 threads do not help (SMT + production running on the same cores).
- Memory: iGPU = +1.34 GiB of GTT (shared RAM) + RSS ~140–280 MiB; CPU = RSS ~0.9–1.25 GiB. The iGPU's 512 MiB reserved VRAM is not used.
- Impact on production (outils/impact_prod.py, short generation while encoding in a loop at 1024): −39 to −46 % throughput with
  the iGPU, −50 % with the 8-thread CPU encoder (noisy measurements: 3 requests, speculative decoding). The iGPU weighs as much as the CPU (shared memory
  bandwidth and thermal envelope) but for half as long.

## Equivalence (outils/banc.py compare; reference = CPU strata-vision, identical to Strata's float32 reference within 1e-5)

| budget | pictures | mean cos | min cos (worst token) | max relative error |
|---|---|---|---|---|
| 300 | 12 | 0.99998 | 0.9957 | 1.7 % |
| 1024 | 6 | 0.99993 | 0.915 (one token, 04_formes) | 1.9 % |
| 1600 | 6 | 0.99993 | 0.971 | 2.3 % |

Same token count and same grid everywhere. The remaining gap comes from the mtmd graph itself (ggml **CPU** vs Strata: same order
of gap, 2.4 % on the gradient) and not from the iGPU's F16 (F16 disabled: same numbers). Without F32 accumulators: mean cos 0.989.

## AMD optimisation (11/12 evening) — "is the kernel optimal?"

Machine: Vega 8 (Renoir, gfx90c, 8 CU, wave64), clock read at a stable 2,000 MHz under load (hwmon, 72–79 °C) → peak **2.05 TFLOPS FP32**,
4.1 TFLOPS packed FP16. RADV exposes neither matrix units (coopmat) nor `VK_VALVE_shader_mixed_float_dot_product`: with an
F32 accumulator (mandatory for equivalence), the ceiling is 2.05 TFLOPS. Dual-channel DDR4-3200 = 51 GB/s theoretical.
Qwen4 tower: 27 layers, d 1152, FFN 4304, 16 heads of 72, **full attention in every layer** (no windows),
4 patches per token before merge. FLOPs: 300 → 1.10 T (attention 14 %), 1024 → 5.27 T (37 %), 1600 → 9.72 T (47 %).

Profile (GGML_VK_PERF_LOGGER, 06_facture_a, 988 tokens = 3,952 patches; GPU ms):

| operation | before | % | after | % | efficiency after |
|---|---|---|---|---|---|
| FLASH_ATTN_EXT (27×) | 4,002 | 47 % | 3,749 | 50 % | ~515 GFLOPS = 25 % of peak |
| MUL_MAT ffn_down | 1,619 | 19 % | 959 | 13 % | 650 → 1,100 GFLOPS |
| MUL_MAT ffn_up | 980 | 12 % | 935 | 12 % | ~1,130 GFLOPS = 55 % |
| MUL_MAT attn_qkv | 781 | 9 % | 752 | 10 % | ~1,120 GFLOPS |
| MUL_MAT attn_out + merge + patches | 330 | 4 % | 323 | 4 % | ~1,070 GFLOPS |
| ADD (222×, biases + residuals + LN biases) | 422 | 5 % | 419 | 6 % | ~29 GB/s (≈ 75 % of practical bandwidth) |
| ROPE, GELU, MUL, NORM, CPY, CONT, UPSCALE | 380 | 4 % | 373 | 5 % | memory-bound |
| **total** | **8,513** | | **7,509** | | 700 GFLOPS average = 34 % of peak |

Outside the GPU: CPU preprocessing 25–60 ms (PNG) to 140 ms (300 dpi JPEG), gap tower − sum of GPU ≈ 60 ms (submits, copies): < 1 %.

Verdict: the matrix products are reasonable for GLSL without matrix units (~55 % of peak, the rest = shared-memory
loads, F16→F32 conversions); **attention is not** (generic scalar shader, 25 % of peak, head size 72 which forces
small blocks); the element-wise ops run at memory bandwidth (only fusion could gain anything).

Trials (1 picture at 1024 unless stated; cos against cpu8; details in mesures.jsonl, readers `essai-*`, `ab-*`):

| trial | tower | equivalence | verdict |
|---|---|---|---|
| start (original lib, F16 mmproj) | 8,584 ms (perf log) | 0.999993 / 0.34 % | |
| FFN padded to 4352 | −560 ms | bit-identical | **kept** |
| flash attention off | +1.9 s (KQ/KQV F32 ~420 GFLOPS + softmax 1.3 s) | better (0.15 %) | rejected |
| F16 accumulator on qkv/out/up only | (noisy) | cos 0.99926, 3.4 % | rejected |
| Q8_0 mmproj | ±0 (~1,020 GFLOPS) | cos 0.99974, 1.9 % | rejected |
| FA: blocks Br 4/16/32, Bc 16/32/64/128, K in shared memory, wg 128 | Bc=32: FA −6 %; the rest null or worse; some combinations give wrong results (the shader does not support them) | | **Bc=32 kept** |
| 128×128 tiles on GCN (disabled by default without coopmat) | −1 to −4 % on the products | identical | **kept** |
| attention with F16 accumulator (`--prec fa16`, reader vk16opt-fa16) | −4 % (7.47 s vs 7.85 in the bench) | mean cos 0.99992 (≥ 0.9999) but error ×2 on some pictures | option, **not default** |
| UMA: GGML_VK_PREFER_HOST_MEMORY | ±0 | | rejected (everything is already in GTT, same DRAM) |
| fusion disabled / stream-K forced or off | ±0 | | nothing to gain |
| overlap CPU preprocessing / iGPU | not done: 0.5–1.8 % and only when several pictures wait | | rejected |
| GGML_VK_MAX_NODES_PER_SUBMIT > 1 | not tried: the gap tower − sum of GPU is < 1 %, so the +8 % noted above came from elsewhere (probably mesa 26.2.6 → 26.3.1 installed at 21:25:52, between the two series) | | kept at 1 (reset risk) |

Result (alternating A/B in the same session, tower only, mesa 26.3.1):

| budget | before | optimised | gain | CPU 8 threads |
|---|---|---|---|---|
| 300 (280 tokens) | 1,578 ms | 1,414 ms | −10 % | 2,344 |
| 1024 (988) | 8,320 ms | 7,544 ms | −9 % | 16,434 |
| 1600 (1,551) | 16,572 ms | 15,180 ms | −8 % | 34,532 |

In the full bench (reader `vk16opt`, protocol time including preprocessing and writing): medians 1,462 / 7,853 / 15,426 ms; the starting
point measured again the same evening (`vk16-base`): 1,024 tokens 8,340 ms. Equivalence unchanged: 300 mean cos 0.99998 (min 0.9967),
1024 0.99993 (min 0.9126, the same token of 04_formes), 1600 0.99993 (min 0.955).
The 9.1 s / 17.5 s of the afternoon were measured with mesa 26.2.6; the same program gives 8.3 s with 26.3.1.

Remaining headroom and cost:
- **Attention** (50 % of the time, 25 % of peak): an attention shader written for GCN (blocks of 64 queries × 64 keys, K/V in shared
  memory, 4×4 tile per thread, F32) could aim at ~50 % of peak → ≈ −1.8 s at 1024 (−24 %), ≈ −5 s at 1600. Cost: several days
  (shader + integration in the local copy + validation), to be maintained outside llama.cpp.
- **Matrix products** (40 %): fine tuning of tiles/registers for GCN → maybe 65–70 % of peak, ≈ −0.6 s at 1024. Cost: 1–2 days
  of trials, uncertain gain.
- **Element-wise** (10 %): bias→product fusion and norm+mul+add → ≈ −0.3 s. Cost: changes to ggml-vulkan.
- F16 attention: −4 % right away, at the price of a doubled error (option `--prec fa16`).
- Physical ceiling: at 2.05 TFLOPS, 5.27 TFLOP cannot go below ~2.6 s at 1024; ~5 s is realistic at best.

System state on 11/12 at 22:00: mesa 26.3.1 installed and loaded by our processes; Xorg, started 24 days earlier, keeps the old
version in memory (cannot be checked without privileges); running kernel 6.18.60 (6.18.67 installed, not rebooted); NVIDIA driver:
615.78 modules loaded, 620.85 tools installed (`nvidia-smi` refused by the kernel) — no effect here, worth knowing for production.
The iGPU's `gpu_busy_percent` shows 99 % and 2,000 MHz even when idle since the 21:25 reset (no visible client
consumes GPU time): the counter is probably wrong; to be checked again after a reboot. No reset during these trials
(kernel log checked before/after each series, ~25 encodes at 1024 and 8 at 1600).

## Incident (worth knowing)

At budget 1600 with the default Vulkan submits, **one iGPU reset** (kernel log 21:25:47: "ring comp_1.1.0
timeout … Process Xorg", successful MODE2 reset, our context "innocent"). The iGPU drives the display (eDP-1, Xorg/XFCE): the session
survived. With 1 node per submit: 4 + 6 + 6 pictures at 1600/1024 and the impact loop without any reset (+8 % time).
Exact cause not established (a starved Xorg compute job?), so the risk is reduced, not excluded.

## Wiring into production (prepared, NOT applied)

`python3 prod/appliquer.py` (preview) then `--ecrire [--budget 1024]` and a restart of the Strata service
at a quiet moment. Vision section: exe strata-vision-radeon-igpu (linked to build-llama-vk-patch), F16 mmproj with FFN 4352, `gpu: false` (no VRAM asked of the RTX), `elastic: true`
(started at the first picture, restarted if dead, stopped after 10 min), `env` GGML_VK_MAX_NODES_PER_SUBMIT=1,
GGML_VK_FA_SCALAR=0,32,0,0,0, GGML_VK_AMD_MM_L=1 (the program's defaults, written so they are visible).
Checked with the `Vision` class of serve/server.py outside the service: startup, 2 pictures at 1024 (8.6 s), cache, restart after death, stop (config from before the optimisation; protocol unchanged, the new one passes the bench).
Rollback: `prod/retour.sh` (puts back `.avant-igpu`) then the same restart. Remember the service description ("CPU encoder").

## Accounting-extraction bench (to do after wiring)

Sets from outils_banc/ensembles_extraction.json (seed 20261211): tuning 60, validation 40, test 66 — **the frozen test set has already been
evaluated** (banc_qwen.py refuses any new variant on it).
1. The budget is server-side: add to `VARIANTES` the labels `complet-1024`, `pretraitement-1024` (same options as
   `complet` / `pretraitement`); the existing 300 results serve as the baseline.
2. Production on iGPU at 1024 → `python -m outils_banc.banc_qwen reglage --variantes pretraitement-1024 complet-1024`.
3. If 1024 wins and the time stays acceptable, same at 1600 (`--budget 1600`, restart) on the tuning set.
4. Chosen budget → validation (40) once. The frozen test set is not run again: decide on validation, or freeze a new test set
   with new documents.
Time to expect: ~7.7 s per page at 1024 (~15.3 s at 1600) against ~2.4 s today, multiplied by the pages (PAGES_LOCAL) and the
re-reads; plus the text model's prefill (3× more image tokens).
