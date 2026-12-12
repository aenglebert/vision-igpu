#!/usr/bin/env python3
"""Impact de l'encodeur iGPU sur la génération de la prod (Strata :8082) : débit d'une courte génération, à vide puis pendant
qu'un encodage iGPU tourne.  Requêtes courtes (128 jetons, sans image), espacées ; à ne lancer que si la prod est au repos.

    python3 outils/impact_prod.py [--n 3] [--budget 1024]
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ICI = Path(__file__).resolve().parent.parent
URL = "http://localhost:8082/v1/chat/completions"


def genere(n_tok=128):
    corps = {"model": "qwen4-35b-a3b-gsq-rco-iq3_xxs", "max_tokens": n_tok, "temperature": 0, "stream": False,
             "messages": [{"role": "user", "content": "Écris une courte histoire (8 phrases) sur un phare au bord de la mer. Réponds directement."}],
             "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL, json.dumps(corps).encode(), {"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    dt = time.monotonic() - t0
    n = d.get("usage", {}).get("completion_tokens", 0)
    return n, dt


def charge_igpu(budget, stop, lecteur="vk16"):
    """Encode en boucle une facture à `budget` jetons sur l'iGPU jusqu'à stop."""
    sys.path.insert(0, str(ICI / "outils"))
    import banc
    r = banc.Lecteur(lecteur, budget, {"GGML_VK_MAX_NODES_PER_SUBMIT": "1"}, "impact")
    (ICI / "out/impact").mkdir(parents=True, exist_ok=True)
    k = 0
    while not stop.is_set():
        r.enc("images/06_facture_a.png", "out/impact/x.sve")
        k += 1
    r.close()
    print(f"  ({lecteur} : {k} encodages pendant la mesure)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--budget", type=int, default=1024)
    ap.add_argument("--lecteur", default="vk16", help="vk16 (iGPU) ou cpu8 (la tour CPU de la prod), pour comparer")
    a = ap.parse_args()
    genere(16)                                     # mise en route
    res = {}
    for cas in ("à vide", "encodeur en charge"):
        stop = threading.Event()
        th = None
        if cas != "à vide":
            th = threading.Thread(target=charge_igpu, args=(a.budget, stop, a.lecteur))
            th.start()
            time.sleep(4)
        v = []
        for _ in range(a.n):
            n, dt = genere()
            v.append(n / dt)
            time.sleep(1)
        stop.set()
        if th:
            th.join()
        res[cas] = v
        print(f"{cas}: " + ", ".join(f"{x:.1f}" for x in v) + " jetons/s (requête entière, préremplissage compris)")
    a0, a1 = sum(res["à vide"]) / a.n, sum(res["encodeur en charge"]) / a.n
    print(f"écart : {100 * (a1 - a0) / a0:+.1f} %")


if __name__ == "__main__":
    main()
