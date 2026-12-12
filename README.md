# vision-igpu

Image encoder for [Strata](https://github.com/Niko1221/Strata) running on an AMD integrated GPU (Vega, Vulkan/RADV) instead of the CPU, using llama.cpp's `mtmd` and ggml-vulkan. Why: on a laptop with a small discrete GPU (here an 8 GB RTX 3070), every MB of VRAM goes to the language model and its expert cache. Running the vision tower on the dGPU would take ~1.5 GB of it (at 1024 tokens); running it on the CPU keeps VRAM free but is slow and competes with the model for CPU cores. The otherwise idle iGPU gives both: **no dGPU VRAM used** (it works from system RAM, ~1.3 GB, loaded only while images arrive) and **about 2× faster than the CPU**.

Drop-in replacement for `strata-vision`: same line protocol and `.sve` output (see `NOTES.md`, in French).

Measured on a Ryzen 7 5800H iGPU (Radeon Vega 8, RADV "RENOIR") (Qwen 35B-A3B vision tower, F16 weights, F32 accumulation): 1024 image tokens in ~7.5 s vs ~16.4 s on 8 CPU threads; embeddings match the CPU encoder (mean cosine 0.9999).

- `src/strata_vision_vk.cpp` — the encoder; `strata_prep/` — Strata's pixel preprocessing.
- `patches/ggml-vulkan-gcn.patch` — tile sizes tuned for GCN iGPUs.
- `outils/` — benchmark, test-image generator, F16 conversion and FFN padding of the mmproj.
- `prod/` — scripts to switch a Strata config to this encoder and back. Machine paths go in `local.env` (copy `local.env.exemple`).

Licence: MIT (see `LICENSE`, third-party notices in `THIRD_PARTY.md`).
