#!/usr/bin/env python3
"""Images de test NON personnelles pour le banc d'équivalence iGPU / CPU.

    python outils/images_test.py <dossier>

Produit une douzaine d'images : motifs synthétiques (dégradés, damiers, bruit, formes, texte),
pages de facture factices (A4 portrait, à 150 dpi) et une « capture » d'écran fictive.
Tout est généré ici (graine fixe) : aucun document réel n'est lu.
"""
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

POLICE = "/usr/share/fonts/TTF/DejaVuSans.ttf"
POLICE_GRAS = "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"
POLICE_MONO = "/usr/share/fonts/TTF/DejaVuSansMono.ttf"


def police(taille, gras=False, mono=False):
    try:
        return ImageFont.truetype(POLICE_MONO if mono else (POLICE_GRAS if gras else POLICE), taille)
    except OSError:
        return ImageFont.load_default()


def degrade(w, h):
    x = np.linspace(0, 1, w)[None, :, None]
    y = np.linspace(0, 1, h)[:, None, None]
    a = np.concatenate([np.broadcast_to(x, (h, w, 1)), np.broadcast_to(y, (h, w, 1)),
                        np.broadcast_to((x + y) / 2, (h, w, 1))], axis=2)
    return Image.fromarray((a * 255).astype(np.uint8))


def damier(w, h, c=24):
    yy, xx = np.mgrid[0:h, 0:w]
    m = ((xx // c + yy // c) % 2).astype(np.uint8) * 255
    return Image.fromarray(np.stack([m, 255 - m // 2, m // 3], axis=2))


def bruit(w, h, rng):
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def formes(w, h, rnd):
    im = Image.new("RGB", (w, h), (235, 240, 245))
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x0, y0 = rnd.randrange(w), rnd.randrange(h)
        x1, y1 = x0 + rnd.randrange(20, w // 3), y0 + rnd.randrange(20, h // 3)
        col = tuple(rnd.randrange(256) for _ in range(3))
        (d.ellipse if rnd.random() < 0.5 else d.rectangle)([x0, y0, x1, y1], fill=col, outline=(0, 0, 0))
    return im.filter(ImageFilter.GaussianBlur(0.6))


def texte(w, h):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    lignes = ["Le vif zéphyr jubile sur les kumquats du clown gracieux.",
              "Portez ce vieux whisky au juge blond qui fume.",
              "0123456789  +-*/=  €  %  @  #  &  ( ) [ ] { }",
              "Voix ambiguë d'un cœur qui au zéphyr préfère les jattes de kiwis."]
    y = 20
    for i in range(18):
        d.text((24, y), lignes[i % len(lignes)], fill="black", font=police(18 + (i % 4) * 4))
        y += 30 + (i % 4) * 4
    return im


def facture(numero, rnd, w=1240, h=1754):
    """Page A4 (150 dpi) d'une facture fictive : société, client, tableau, totaux TVA belge."""
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    fournisseurs = ["Imprimerie Fictive SRL", "Boulangerie de l'Exemple SA", "Garage Imaginaire SPRL", "Bureau Test & Co"]
    clients = ["Client Démo SRL", "Société Exemple SA", "Jean Testeur", "ASBL Factice"]
    f, c = fournisseurs[numero % 4], clients[(numero + 1) % 4]
    d.rectangle([60, 60, 560, 180], outline=(40, 70, 140), width=3)
    d.text((80, 80), f, fill=(40, 70, 140), font=police(30, gras=True))
    d.text((80, 125), "Rue de l'Exemple 1, 1000 Bruxelles — TVA BE 0123.456.789", fill="black", font=police(16))
    d.text((760, 80), f"FACTURE n° 2026-{1000 + numero}", fill="black", font=police(28, gras=True))
    d.text((760, 125), f"Date : {rnd.randrange(1, 29):02d}/{rnd.randrange(1, 13):02d}/2026", fill="black", font=police(20))
    d.text((760, 155), f"Échéance : 30 jours", fill="black", font=police(20))
    d.text((760, 230), "Facturé à :", fill="black", font=police(20, gras=True))
    d.text((760, 260), c, fill="black", font=police(20))
    d.text((760, 290), "Avenue Factice 42, 4000 Liège", fill="black", font=police(18))
    y = 420
    cols = [60, 640, 800, 960, 1180]
    d.rectangle([60, y, 1180, y + 40], fill=(225, 230, 240))
    for x, t in zip(cols, ["Description", "Qté", "PU HTVA", "Total"]):
        d.text((x + 10, y + 8), t, fill="black", font=police(20, gras=True))
    y += 50
    total = 0.0
    articles = ["Papier A4 80 g (ramette)", "Cartouche d'encre noire", "Reliure spirale", "Heure de main-d'œuvre",
                "Pain de campagne", "Pneu 205/55 R16", "Vidange + filtre", "Classeur à levier", "Agrafes 26/6 (boîte)"]
    for i in range(rnd.randrange(5, 12)):
        q, pu = rnd.randrange(1, 20), rnd.randrange(150, 25000) / 100
        total += q * pu
        d.text((70, y), articles[(i + numero) % len(articles)], fill="black", font=police(18))
        d.text((650, y), str(q), fill="black", font=police(18, mono=True))
        d.text((810, y), f"{pu:8.2f} €", fill="black", font=police(18, mono=True))
        d.text((970, y), f"{q * pu:9.2f} €", fill="black", font=police(18, mono=True))
        d.line([60, y + 32, 1180, y + 32], fill=(200, 200, 200))
        y += 42
    tva = total * 0.21
    y += 30
    for lab, v in [("Total HTVA", total), ("TVA 21 %", tva), ("Total TVAC", total + tva)]:
        d.text((760, y), lab, fill="black", font=police(20, gras=lab.startswith("Total TVAC")))
        d.text((970, y), f"{v:9.2f} €", fill="black", font=police(20, mono=True))
        y += 36
    d.text((60, h - 120), "IBAN BE00 0000 0000 0000 — BIC TESTBEBB — Communication structurée +++000/0000/00000+++",
           fill=(80, 80, 80), font=police(16))
    d.text((60, h - 90), "Document factice généré pour un banc de test — aucune valeur légale.", fill=(120, 120, 120), font=police(14))
    return im


def scan(im, rnd):
    """Effet « scan » : légère rotation, grain, teinte papier, compression JPEG ensuite."""
    im = im.rotate(rnd.uniform(-1.2, 1.2), resample=Image.BICUBIC, expand=False, fillcolor=(250, 248, 240))
    a = np.asarray(im).astype(np.int16)
    a = a + np.random.default_rng(7).integers(-12, 12, a.shape)
    a = np.clip(a * np.array([0.98, 0.97, 0.93]), 0, 255).astype(np.uint8)
    return Image.fromarray(a)


def capture(w=1920, h=1080):
    """Capture d'écran fictive : barre de titre, menu, tableau de chiffres."""
    im = Image.new("RGB", (w, h), (245, 245, 247))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, w, 40], fill=(50, 54, 62))
    d.text((16, 8), "Tableur — budget_fictif.ods", fill="white", font=police(18))
    d.rectangle([0, 40, 260, h], fill=(230, 232, 236))
    for i, t in enumerate(["Accueil", "Insertion", "Formules", "Données", "Affichage"]):
        d.text((20, 70 + 40 * i), t, fill="black", font=police(18))
    for r in range(24):
        for c in range(8):
            x, y = 280 + c * 200, 60 + r * 40
            d.rectangle([x, y, x + 200, y + 40], outline=(200, 200, 205))
            t = chr(65 + c) + str(r + 1) if r == 0 else f"{(r * 37 + c * 113) % 9973 / 7:.2f}"
            d.text((x + 8, y + 10), t, fill="black", font=police(16, mono=True))
    return im


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "images")
    out.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(1234)
    rng = np.random.default_rng(1234)
    images = {
        "01_degrade.png": degrade(1024, 768),
        "02_damier.png": damier(800, 1200),
        "03_bruit.png": bruit(640, 480, rng),
        "04_formes.png": formes(1600, 900, rnd),
        "05_texte.png": texte(1200, 800),
        "06_facture_a.png": facture(1, rnd),
        "07_facture_b.png": facture(2, rnd),
        "08_capture.png": capture(),
        "10_petite.png": formes(200, 150, rnd),
        "11_panorama.png": degrade(3000, 600),
    }
    for nom, im in images.items():
        im.save(out / nom)
    scan(facture(3, rnd), rnd).save(out / "09_facture_scan.jpg", quality=85)
    scan(facture(4, rnd), rnd).resize((2480, 3508), Image.BICUBIC).save(out / "12_facture_300dpi.jpg", quality=90)
    for p in sorted(out.iterdir()):
        with Image.open(p) as im:
            print(f"{p.name}: {im.size[0]}x{im.size[1]}")


if __name__ == "__main__":
    main()
