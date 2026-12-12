"""Chemins propres à la machine : variables d'environnement, sinon fichier local.env (non versionné) à la racine."""
import os
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent


def chemin(nom):
    if os.environ.get(nom):
        return os.environ[nom]
    f = ICI / "local.env"
    if f.exists():
        for ligne in f.read_text().splitlines():
            if "=" in ligne and not ligne.lstrip().startswith("#"):
                k, v = ligne.split("=", 1)
                if k.strip() == nom:
                    return v.strip()
    raise SystemExit(f"{nom} non défini : exporte-le ou ajoute-le dans local.env (voir local.env.exemple)")
