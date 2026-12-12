#!/usr/bin/env python3
"""Banc du lecteur d'images : vitesse et équivalence des embeddings (fichiers SVE1) entre lecteurs.

    python3 outils/banc.py encode --lecteur <nom> --budget 300 [--repeat 2] <images...>
    python3 outils/banc.py compare --ref cpu8 --test vk16 --budget 300
    python3 outils/banc.py tableau

Lecteurs (voir LECTEURS) : le strata-vision de la prod (CPU, 8 ou 16 fils) et strata-vision-radeon-igpu (iGPU, mmproj BF16 ou F16, ou CPU ggml).
Chaque lecteur parle le protocole de Strata : READY / ENC <image> <sortie> -> OK <n> <nx> <ny> <ms> / QUIT.
Les fichiers vont dans out/<lecteur>/<budget>/<image>.sve ; les mesures dans mesures.jsonl (écrasé par clé lecteur+budget+image).
"""
import argparse
import json
import os
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chemins import chemin  # noqa: E402

M = chemin("VISION_MODELES")
MMPROJ = f"{M}/mmproj-Qwen4-35B-A3B-Vision.gguf"
MMPROJ16 = str(ICI / "modeles/mmproj-Qwen4-35B-A3B-Vision-F16.gguf")
MMPROJ16P = str(ICI / "modeles/mmproj-Qwen4-35B-A3B-Vision-F16-ff4352.gguf")   # FFN complétées à 4352 (outils/mmproj_pad_ffn.py)
MODELE = f"{M}/" + chemin("VISION_MODELE_TEXTE")
STRATA = chemin("STRATA_VISION_CPU")
VK = str(ICI / "build/strata-vision-radeon-igpu")

LECTEURS = {
    "cpu8": ([STRATA, "--mmproj", MMPROJ, "--model", MODELE, "--threads", "8"], {"CUDA_VISIBLE_DEVICES": "-1"}),
    "cpu16": ([STRATA, "--mmproj", MMPROJ, "--model", MODELE, "--threads", "16"], {"CUDA_VISIBLE_DEVICES": "-1"}),
    "vk": ([VK, "--mmproj", MMPROJ, "--model", MODELE, "--quiet"], {}),
    "vk16": ([VK, "--mmproj", MMPROJ16, "--model", MODELE, "--quiet"], {}),
    "vk16-nofa": ([VK, "--mmproj", MMPROJ16, "--model", MODELE, "--quiet", "--flash-attn", "off"], {}),
    # « opt » : mmproj F16 à FFN complétées + ggml-vulkan local (patches/ggml-vulkan-gcn.patch, réglages par défaut du programme)
    "vk16opt": ([VK, "--mmproj", MMPROJ16P, "--model", MODELE, "--quiet"], {}),
    "vk16opt-fa16": ([VK, "--mmproj", MMPROJ16P, "--model", MODELE, "--quiet", "--prec", "fa16"], {}),
    "ggmlcpu8": ([VK, "--mmproj", MMPROJ, "--model", MODELE, "--quiet", "--cpu", "--threads", "8"], {}),
}
MESURES = ICI / "mesures.jsonl"


def gtt_used():
    """Mémoire GTT (RAM système prise par l'iGPU amdgpu) et VRAM réservée utilisée, en Mio."""
    for c in Path("/sys/class/drm").glob("card[0-9]"):
        d = c / "device"
        try:
            if (d / "vendor").read_text().strip() == "0x1002":
                return int((d / "mem_info_gtt_used").read_text()) >> 20, int((d / "mem_info_vram_used").read_text()) >> 20
        except OSError:
            pass
    return None, None


class Lecteur:
    def __init__(self, nom, budget, extra_env=None, tag=None, extra_args=()):
        args, env = LECTEURS[nom]
        args = args + list(extra_args) + ["--max-tokens", str(budget)]
        self.log = open(ICI / f"out/{tag or nom}-{budget}.stderr.log", "w")
        e = dict(os.environ, **env, **(extra_env or {}))
        gtt0 = gtt_used()
        t0 = time.monotonic()
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1, env=e, cwd=ICI)
        line = self.p.stdout.readline()
        self.charge_s = time.monotonic() - t0
        if not line.startswith("READY"):
            raise SystemExit(f"{nom}: pas de READY : {line!r}")
        gtt1 = gtt_used()
        self.gtt_mib = (gtt1[0] - gtt0[0]) if gtt0[0] is not None else None
        self.vram_mib = (gtt1[1] - gtt0[1]) if gtt0[1] is not None else None
        self.ready = line.strip()

    def rss_mib(self):
        st = Path(f"/proc/{self.p.pid}/status").read_text()
        val = {l.split(":")[0]: int(l.split()[1]) for l in st.splitlines() if l.startswith(("VmRSS", "VmHWM"))}
        return val["VmRSS"] >> 10, val["VmHWM"] >> 10

    def enc(self, img, out):
        t0 = time.monotonic()
        self.p.stdin.write(f"ENC {img} {out}\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline().strip()
        return line, (time.monotonic() - t0) * 1000

    def close(self):
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()
        self.log.close()


def charge(cle):
    out = {}
    if MESURES.exists():
        for l in MESURES.read_text().splitlines():
            if l.strip():
                d = json.loads(l)
                out[(d["lecteur"], d["budget"], d.get("image", "_"))] = d
    return out


def enregistre(nouv):
    tout = charge(None)
    for d in nouv:
        tout[(d["lecteur"], d["budget"], d.get("image", "_"))] = d
    MESURES.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in tout.values()))


def cmd_encode(a):
    tag = a.tag or a.lecteur
    rep = ICI / f"out/{tag}/{a.budget}"
    rep.mkdir(parents=True, exist_ok=True)
    r = Lecteur(a.lecteur, a.budget, dict(kv.split("=", 1) for kv in a.env), tag, a.arg)
    a.lecteur = tag
    print(f"{a.lecteur} budget {a.budget}: {r.ready}, chargé en {r.charge_s:.2f} s, GTT +{r.gtt_mib} Mio, VRAM +{r.vram_mib} Mio, RSS {r.rss_mib()[0]} Mio")
    res = [{"lecteur": a.lecteur, "budget": a.budget, "image": "_", "charge_s": round(r.charge_s, 2), "gtt_mib": r.gtt_mib, "vram_mib": r.vram_mib}]
    for img in a.images:
        nom = Path(img).stem
        out = rep / f"{nom}.sve"
        ms = []
        for k in range(1 + a.repeat):
            line, wall = r.enc(os.path.relpath(img, ICI), os.path.relpath(out, ICI))
            if not line.startswith("OK"):
                print(f"  {nom}: {line}")
                break
            ms.append(float(line.split()[4]))
        else:
            n, nx, ny = (int(x) for x in line.split()[1:4])
            t = statistics.median(ms[1:]) if len(ms) > 1 else ms[0]
            print(f"  {nom}: {n} jetons ({nx}x{ny}), {t:.0f} ms (1re {ms[0]:.0f})")
            res.append({"lecteur": a.lecteur, "budget": a.budget, "image": nom, "n": n, "nx": nx, "ny": ny, "ms": t, "ms_premier": ms[0]})
    rss, hwm = r.rss_mib()
    gtt = gtt_used()
    res[0].update(rss_mib=rss, hwm_mib=hwm)
    print(f"  RSS {rss} Mio (pic {hwm}), GTT total iGPU maintenant {gtt[0]} Mio")
    r.close()
    enregistre(res)


def lit_sve(p):
    b = Path(p).read_bytes()
    magic, n, nx, ny, d = struct.unpack("<5i", b[:20])
    assert magic == 0x31455653, p
    return n, nx, ny, np.frombuffer(b[20:], dtype=np.float32).reshape(n, d)


def cmd_compare(a):
    rref, rtest = ICI / f"out/{a.ref}/{a.budget}", ICI / f"out/{a.test}/{a.budget}"
    lignes = []
    for p in sorted(rref.glob("*.sve")):
        q = rtest / p.name
        if not q.exists():
            continue
        n1, x1, y1, A = lit_sve(p)
        n2, x2, y2, B = lit_sve(q)
        if (n1, x1, y1) != (n2, x2, y2):
            print(f"{p.stem}: FORME DIFFÉRENTE {n1} {x1}x{y1} vs {n2} {x2}x{y2}")
            continue
        A64, B64 = A.astype(np.float64), B.astype(np.float64)
        cos = (A64 * B64).sum(1) / (np.linalg.norm(A64, axis=1) * np.linalg.norm(B64, axis=1) + 1e-30)
        rel = np.linalg.norm(A64 - B64) / np.linalg.norm(A64)
        glob = float((A64 * B64).sum() / (np.linalg.norm(A64) * np.linalg.norm(B64)))
        lignes.append({"image": p.stem, "n": n1, "cos_min": float(cos.min()), "cos_moy": float(cos.mean()), "cos_glob": glob, "ecart_rel": float(rel),
                       "max_abs": float(np.abs(A64 - B64).max())})
    print(f"{a.test} contre {a.ref}, budget {a.budget}")
    print(f"{'image':22s} {'jetons':>6s} {'cos min':>8s} {'cos moy':>8s} {'cos glob':>8s} {'écart rel':>9s} {'max|d|':>7s}")
    for l in lignes:
        print(f"{l['image']:22s} {l['n']:6d} {l['cos_min']:8.5f} {l['cos_moy']:8.5f} {l['cos_glob']:8.5f} {l['ecart_rel']:9.5f} {l['max_abs']:7.4f}")
    if lignes:
        print(f"{'ENSEMBLE':22s} {'':6s} {min(l['cos_min'] for l in lignes):8.5f} {statistics.mean(l['cos_moy'] for l in lignes):8.5f} "
              f"{min(l['cos_glob'] for l in lignes):8.5f} {max(l['ecart_rel'] for l in lignes):9.5f}")
    (ICI / "out/comparaisons").mkdir(parents=True, exist_ok=True)
    (ICI / f"out/comparaisons/{a.test}_vs_{a.ref}_{a.budget}.json").write_text(json.dumps(lignes, indent=1))


def cmd_tableau(a):
    tout = charge(None)
    lecteurs = sorted({k[0] for k in tout})
    budgets = sorted({k[1] for k in tout})
    for b in budgets:
        print(f"\n### budget {b}")
        imgs = sorted({k[2] for k in tout if k[1] == b and k[2] != "_"})
        print("image".ljust(22) + "".join(l.rjust(11) for l in lecteurs))
        for i in imgs:
            row = i.ljust(22)
            for l in lecteurs:
                d = tout.get((l, b, i))
                row += (f"{d['ms']:.0f} ({d['n']})" if d else "-").rjust(11)
            print(row)
        row = "chargement s".ljust(22)
        for l in lecteurs:
            d = tout.get((l, b, "_"))
            row += (f"{d['charge_s']:.1f}" if d else "-").rjust(11)
        print(row)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("encode")
    e.add_argument("--lecteur", required=True, choices=LECTEURS)
    e.add_argument("--budget", type=int, required=True)
    e.add_argument("--repeat", type=int, default=0)
    e.add_argument("--env", action="append", default=[], help="NOM=VALEUR pour le lecteur")
    e.add_argument("--arg", action="append", default=[], help="argument de plus pour le lecteur (répétable)")
    e.add_argument("--tag", help="nom du résultat (défaut : le lecteur)")
    e.add_argument("images", nargs="+")
    c = sp.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--test", required=True)
    c.add_argument("--budget", type=int, required=True)
    sp.add_parser("tableau")
    a = ap.parse_args()
    {"encode": cmd_encode, "compare": cmd_compare, "tableau": cmd_tableau}[a.cmd](a)


if __name__ == "__main__":
    main()
