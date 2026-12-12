#!/usr/bin/env python3
"""Passe l'encodeur d'images de la prod Strata (:8082) sur l'iGPU — NE RIEN LANCER sans l'accord d'Alex.

    python3 prod/appliquer.py                 # montre seulement ce qui changerait (par défaut)
    python3 prod/appliquer.py --ecrire [--budget 1024]
    systemctl --user restart agent-local-modele.service     # à faire à la main, quand Iris/OpenCode n'ont rien en cours

Ce que ça fait : copie la config en <config>.avant-igpu (une seule fois, jamais écrasée), puis remplace la section « vision »
par celle de l'iGPU (VISION ci-dessous) et ajoute une note.  Retour arrière : prod/retour.sh.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ICI / "outils"))
from chemins import chemin  # noqa: E402

CONFIG = Path(chemin("STRATA_CONFIG"))
M = chemin("VISION_MODELES")


def vision(budget):
    return {
        "exe": str(ICI / "build/strata-vision-radeon-igpu"),
        # F16 + FFN complétées par des zéros 4304 -> 4352 (outils/mmproj_pad_ffn.py) : sortie identique bit à bit, ~-7 % de temps
        "mmproj": str(ICI / "modeles/mmproj-Qwen4-35B-A3B-Vision-F16-ff4352.gguf"),
        "model": f"{M}/" + chemin("VISION_MODELE_TEXTE"),
        # "gpu": false volontairement : pour server.py c'est un lecteur « CPU » (aucune VRAM demandée au cache d'experts de la RTX,
        # pas de --gpu) ; le programme choisit lui-même l'iGPU (pilote RADV seul, refuse tout GPU discret)
        "gpu": False,
        "max_tokens": budget,
        "threads": 8,
        # élastique : démarré à la première image, arrêté après 10 min sans image (rend ~1,4 Go de GTT) ; surtout, un lecteur mort
        # (remise à zéro de l'iGPU) est relancé à l'image suivante (Service._vision_up), ce que la section non élastique ne fait pas
        "elastic": True,
        "elastic_idle_s": 600,
        # un nœud ggml par soumission Vulkan, attention en blocs de 32 colonnes, tuiles 128x128 sur GCN (déjà les défauts du
        # programme, qui est lié à la copie locale build-llama-vk-patch ; écrits ici pour qu'on les voie)
        "env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "1", "GGML_VK_FA_SCALAR": "0,32,0,0,0", "GGML_VK_AMD_MM_L": "1"},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecrire", action="store_true")
    ap.add_argument("--budget", type=int, default=1024)
    a = ap.parse_args()
    cfg = json.loads(CONFIG.read_text())
    avant = cfg.get("vision")
    apres = vision(a.budget)
    for k in ("exe", "mmproj"):
        if not Path(apres[k]).exists():
            sys.exit(f"manque {apres[k]} (construire / convertir d'abord, voir NOTES.md)")
    print("section vision actuelle :\n" + json.dumps(avant, indent=1, ensure_ascii=False))
    print("section vision proposée :\n" + json.dumps(apres, indent=1, ensure_ascii=False))
    if not a.ecrire:
        print("\n(rien d'écrit : --ecrire pour appliquer)")
        return
    sauve = CONFIG.with_name(CONFIG.name + ".avant-igpu")
    if not sauve.exists():
        shutil.copy2(CONFIG, sauve)
    cfg["vision"] = apres
    cfg["_note_vision"] = (f"Encodeur d'images sur l'iGPU AMD (strata-vision-radeon-igpu, mtmd + ggml Vulkan local, mmproj F16 FFN 4352, {a.budget} jetons), "
                           f"banc ~/Dev/projects/llm/vision-igpu. Retour : {sauve.name} (ou prod/retour.sh).")
    CONFIG.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n")
    print(f"\nécrit {CONFIG} (sauvegarde {sauve}). Redémarrage à la main : systemctl --user restart agent-local-modele.service")


if __name__ == "__main__":
    main()
