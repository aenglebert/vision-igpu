#!/usr/bin/env python3
"""Helpers for install.sh: read a Strata config's "vision" section, propose / apply the iGPU one, make a test picture.

    python3 outils/strata_config.py show  <strata-config.json>              # prints exe, mmproj and model of the vision section (shell syntax)
    python3 outils/strata_config.py print <exe> <mmproj> <model> [--budget 1024]
    python3 outils/strata_config.py apply <strata-config.json> <exe> <mmproj> <model> [--budget 1024]
    python3 outils/strata_config.py restore <strata-config.json>
    python3 outils/strata_config.py testimage <out.png>

"apply" copies the config to <config>.before-vision-igpu once (never overwritten), then replaces only the "vision" section.
"restore" puts that copy back.  Nothing else in the config is changed.
"""
import argparse
import json
import shlex
import shutil
import struct
import sys
import zlib
from pathlib import Path

BACKUP_SUFFIX = ".before-vision-igpu"


def section(exe, mmproj, model, budget):
    return {
        "exe": str(Path(exe).resolve()),
        "mmproj": str(Path(mmproj).resolve()),
        "model": str(Path(model).resolve()),
        # false on purpose: for Strata's server this is a "CPU" reader, so it asks the engine's GPU for no VRAM;
        # the program itself picks the integrated GPU (RADV only) and refuses a discrete GPU
        "gpu": False,
        "max_tokens": budget,
        # on demand: started with the first picture, stopped after elastic_idle_s without one (gives back ~1.3 GiB of RAM),
        # and restarted at the next picture if it died (e.g. after a GPU reset)
        "elastic": True,
        "elastic_idle_s": 600,
    }


def resolve(cfg_path, p):
    if not p:
        return None
    q = Path(p).expanduser()
    if not q.is_absolute():
        q = (Path(cfg_path).resolve().parent / q)
    return str(q)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("show")
    s.add_argument("config")
    for name in ("print", "apply"):
        p = sp.add_parser(name)
        if name == "apply":
            p.add_argument("config")
        p.add_argument("exe")
        p.add_argument("mmproj")
        p.add_argument("model")
        p.add_argument("--budget", type=int, default=1024)
    r = sp.add_parser("restore")
    r.add_argument("config")
    t = sp.add_parser("testimage")
    t.add_argument("out")
    a = ap.parse_args()

    if a.cmd == "show":
        v = json.loads(Path(a.config).read_text()).get("vision") or {}
        for k in ("exe", "mmproj", "model"):
            print(f"CUR_{k}={shlex.quote(resolve(a.config, v.get(k)) or '')}")
    elif a.cmd == "print":
        print(json.dumps({"vision": section(a.exe, a.mmproj, a.model, a.budget)}, indent=2))
    elif a.cmd == "apply":
        cfg_path = Path(a.config)
        cfg = json.loads(cfg_path.read_text())
        backup = cfg_path.with_name(cfg_path.name + BACKUP_SUFFIX)
        if not backup.exists():
            shutil.copy2(cfg_path, backup)
        cfg["vision"] = section(a.exe, a.mmproj, a.model, a.budget)
        cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote the vision section of {cfg_path} (backup: {backup})")
    elif a.cmd == "restore":
        cfg_path = Path(a.config)
        backup = cfg_path.with_name(cfg_path.name + BACKUP_SUFFIX)
        if not backup.exists():
            sys.exit(f"no {backup}: nothing to restore")
        shutil.copy2(backup, cfg_path)
        print(f"restored {cfg_path} from {backup}")
    elif a.cmd == "testimage":
        # a 320x240 RGB gradient as a PNG, written without any imaging library
        w, h = 320, 240
        raw = b"".join(b"\x00" + bytes(c for x in range(w) for c in (x * 255 // w, y * 255 // h, 128)) for y in range(h))
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
        Path(a.out).write_bytes(png)


if __name__ == "__main__":
    main()
