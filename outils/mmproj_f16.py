#!/usr/bin/env python3
"""Copie d'un mmproj GGUF avec les tenseurs BF16 convertis en F16 (le reste à l'identique).

    PYTHONPATH=<llama.cpp>/gguf-py python3 outils/mmproj_f16.py <entrée.gguf> <sortie.gguf>

Pourquoi : sur l'iGPU Renoir (pas d'instructions bf16), ggml Vulkan fait ses produits matriciels BF16 à ~410 GFLOPS
contre ~1 040 en F16 (mesuré, GGML_VK_PERF_LOGGER).  Conversion sans perte ici : max |w| = 1,19 (F16 va à 65 504),
11 bits de mantisse ≥ 8 de BF16 ; seuls 0,4 % des poids (|w| < 6,1e-5) passent en sous-normaux F16 (précision réduite).
"""
import sys

import numpy as np
import gguf


def main(src, dst):
    r = gguf.GGUFReader(src)
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(dst, arch)
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        vt = f.types[0]
        v = f.contents()
        if k == "general.file_type":
            v = int(gguf.LlamaFileType.MOSTLY_F16)
        if vt == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, v, vt, sub_type=f.types[-1])
        else:
            w.add_key_value(k, v, vt)
    n = 0
    for t in r.tensors:
        shape = list(reversed([int(x) for x in t.shape]))       # GGUF : ordre ggml (ne0 d'abord) -> numpy
        if t.tensor_type == gguf.GGMLQuantizationType.BF16:
            a = (np.asarray(t.data).view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
            w.add_tensor(t.name, a.astype(np.float16))
            n += 1
        else:
            a = np.asarray(t.data).reshape(shape)
            w.add_tensor(t.name, a, raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{n} tenseurs BF16 -> F16, écrit {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
