#!/usr/bin/env python3
"""Copie d'un mmproj GGUF dont la largeur intermédiaire des FFN (4304) est complétée par des zéros jusqu'à un multiple de M (128).

    PYTHONPATH=<llama.cpp>/gguf-py python3 outils/mmproj_pad_ffn.py <entrée.gguf> <sortie.gguf> [--multiple 128]

Pourquoi : sur l'iGPU (ggml Vulkan, tuiles 64x64, pas d'unités matricielles), le produit ffn_down a k = 4304, qui n'est pas
multiple de l'alignement des shaders : variante non alignée à ~650 GFLOPS contre ~1 080 pour les autres produits (profil à 1024
jetons : 1,62 s sur 8,5 s).  Exact par construction : ffn_up reçoit des lignes de poids nulles et un biais nul, GELU(0) = 0, et
ffn_down reçoit des colonnes nulles ; la sortie est mathématiquement identique (seules des additions de zéros en plus).
Ce fichier ne sert qu'au lecteur iGPU (strata-vision CPU garde son mmproj).
"""
import argparse

import numpy as np
import gguf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--multiple", type=int, default=128)
    a = ap.parse_args()
    r = gguf.GGUFReader(a.src)
    ff = int(r.fields["clip.vision.feed_forward_length"].contents())
    ffp = -(-ff // a.multiple) * a.multiple
    arch = r.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(a.dst, arch)
    for k, f in r.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        vt = f.types[0]
        v = f.contents()
        if k == "clip.vision.feed_forward_length":
            v = ffp
        if vt == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, v, vt, sub_type=f.types[-1])
        else:
            w.add_key_value(k, v, vt)
    n = 0
    for t in r.tensors:
        shape = list(reversed([int(x) for x in t.shape]))       # ordre numpy (lignes, colonnes)
        raw = t.tensor_type not in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32)
        a_ = np.asarray(t.data).reshape(shape)
        if ".ffn_up." in t.name or ".ffn_down." in t.name:
            assert not raw, f"{t.name} : type {t.tensor_type.name} non géré (F16/F32 seulement)"
            if ".ffn_up.weight" in t.name:              # (ff, n_embd) -> (ffp, n_embd)
                assert a_.shape[0] == ff
                a_ = np.concatenate([a_, np.zeros((ffp - ff, a_.shape[1]), a_.dtype)], 0)
                n += 1
            elif ".ffn_up.bias" in t.name:              # (ff,) -> (ffp,)
                assert a_.shape[0] == ff
                a_ = np.concatenate([a_, np.zeros(ffp - ff, a_.dtype)])
                n += 1
            elif ".ffn_down.weight" in t.name:          # (n_embd, ff) -> (n_embd, ffp)
                assert a_.shape[1] == ff
                a_ = np.concatenate([a_, np.zeros((a_.shape[0], ffp - ff), a_.dtype)], 1)
                n += 1
        if raw:
            w.add_tensor(t.name, a_, raw_dtype=t.tensor_type)
        else:
            w.add_tensor(t.name, np.ascontiguousarray(a_))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"FFN {ff} -> {ffp} : {n} tenseurs complétés, écrit {a.dst}")


if __name__ == "__main__":
    main()
