# Encodeur d'images de Strata sur l'iGPU AMD (Renoir, Vulkan RADV)

État au 11/12/2026 (soir) : **fonctionne, équivalent, ~2,1–2,3× plus rapide que le CPU à 1024–1600 jetons après optimisation
(−9 % de plus, voir « Optimisation AMD »). Non branché en prod.**

## Contrat de strata-vision (ce que server.py attend)

- Lancement : `exe --mmproj M --model T [--gpu] [--threads N] --max-tokens B [--min-tokens m]`, cwd = dossier de travail du serveur.
- stdout : `READY <n_embd> <lecteur>` (ou `ERR ...`), puis par ligne `ENC <image> <sortie>` → `OK <n> <nx> <ny> <ms>` ou `ERR ...` ; `QUIT`.
  `ERR cannot read the image` déclenche une conversion PNG côté serveur puis un nouvel essai. Tout le reste va sur stderr (journal).
- Fichier `.sve` : int32 `{0x31455653 'SVE1', n, nx, ny, n_embd}` puis float32 `[n][n_embd]` ; ligne i en x = i % nx, y = i / nx
  sur la grille après fusion 2×2 (1 jeton = 32×32 px). Pas de jetons début/fin d'image dans le fichier ; les positions M-RoPE sont
  calculées par le moteur à partir de nx, ny (ligne `GENI`).
- Une image au-delà de budget + 1/8 est refusée (`ERR the picture became ...`).

## strata-vision-radeon-igpu (src/strata_vision_radeon_igpu.cpp)

- Préparation des pixels = celle de Strata (strata_prep/, copiée de strata-0228 : stb_image, smart_resize, bicubique exact Pillow,
  remplissage centré) ; mtmd reçoit l'image déjà à sa taille (sa mise à l'échelle est une copie ; vérifié par le nombre de jetons).
- Tour = mtmd (llama.cpp src-latest 65c9b15, projecteur `qwen3vl_merger` reconnu) sur ggml Vulkan. Depuis le 11/12 soir :
  **copie locale** `deps/llama-src` (clone de src-latest) + `patches/ggml-vulkan-gcn.patch`, build `build-llama-vk-patch/`
  (SPIRV-Headers locaux dans deps/, le dépôt llama.cpp n'est pas modifié). L'ancien build d'origine `build-llama-vulkan/` reste
  pour comparer (`LD_LIBRARY_PATH=build-llama-vulkan/bin`).
- Vocabulaire seulement du modèle texte (`vocab_only`, mtmd encadre l'image de `<|vision_start|>`/`<|vision_end|>`).
- RTX jamais touchée : seul l'ICD RADV est chargé (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json`), refus de tout GPU non intégré.
- **Accumulateurs F32 forcés** (rappel d'évaluation du planificateur → `ggml_prec_set_acc(F32)` sur MUL_MAT / FLASH_ATTN_EXT) :
  sans ça, ggml Vulkan accumule en F16 sur Vega (pas d'unités matricielles) → cos moyen 0,989, min 0,22.
- **mmproj F16** (`outils/mmproj_f16.py`, modeles/) : BF16 sur Renoir = ~410 GFLOPS, F16 = ~1 000–1 400. Conversion sans perte utile
  (max |w| 1,19 ; 0,4 % des poids en sous-normaux F16). La tour CPU de Strata lit aussi ce fichier.
- **mmproj F16 à FFN 4352** (`outils/mmproj_pad_ffn.py` → `modeles/mmproj-Qwen4-35B-A3B-Vision-F16-ff4352.gguf`, celui du lecteur iGPU) :
  largeur FFN 4304 complétée par des zéros (lignes de ffn_up + biais nuls, GELU(0)=0, colonnes de ffn_down nulles). Sortie
  identique bit à bit ; ffn_down passe de la variante non alignée (~650 GFLOPS) à ~1 080.
- **1 nœud par soumission Vulkan** (`GGML_VK_MAX_NODES_PER_SUBMIT=1`, défaut du programme) : voir « Incident ».
- Sortie code 4 si la tour échoue (contexte Vulkan perdu) : le serveur relance le lecteur à l'image suivante (section élastique).

Construire :
```
git clone ~/Dev/projects/llm/llama.cpp/src-latest deps/llama-src && git -C deps/llama-src checkout 65c9b15 \
  && git -C deps/llama-src apply ../../patches/ggml-vulkan-gcn.patch
cmake -S deps/llama-src -B build-llama-vk-patch -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=$PWD/deps/prefix -DGGML_VULKAN=ON -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_HTML=OFF -DLLAMA_CURL=OFF
ninja -C build-llama-vk-patch mtmd llama ggml-vulkan          # ~5 min (shaders)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && ninja -C build
PYTHONPATH=~/Dev/projects/llm/llama.cpp/src-latest/gguf-py python3 outils/mmproj_f16.py <mmproj BF16> modeles/mmproj-Qwen4-35B-A3B-Vision-F16.gguf
PYTHONPATH=~/Dev/projects/llm/llama.cpp/src-latest/gguf-py python3 outils/mmproj_pad_ffn.py modeles/mmproj-Qwen4-35B-A3B-Vision-F16.gguf \
  modeles/mmproj-Qwen4-35B-A3B-Vision-F16-ff4352.gguf
```
(`/usr/bin/cmake` : celui de ~/.local/bin est cassé.)

## Mesures (outils/banc.py, mesures.jsonl) — médianes, ms par image, chargement à part (~0,8–1,6 s)

| budget | CPU 8 fils (prod) | CPU 16 fils | iGPU F16 | gain iGPU / CPU 8 |
|---|---|---|---|---|
| 300 (~284 jetons) | 2 344 | 3 481 | 1 715 | ×1,4 |
| 1024 (~997) | 16 434 | 19 924 | 9 142 | ×1,8 |
| 1600 (~1 521) | 34 532 | 33 931 | 17 532 | ×2,0 |

Après optimisation (lecteur `vk16opt`, mesa 26.3.1) : 1 462 / 7 853 / 15 426 ms, soit ×1,6 / ×2,1 / ×2,2 contre le CPU 8 fils
(détails et A/B dans « Optimisation AMD »).

- 16 fils n'aide pas (SMT + la prod sur les mêmes cœurs).
- Mémoire : iGPU = +1,34 Gio de GTT (RAM partagée) + RSS ~140–280 Mio ; CPU = RSS ~0,9–1,25 Gio. VRAM réservée iGPU 512 Mio non utilisée.
- Impact sur la prod (outils/impact_prod.py, génération courte pendant un encodage en boucle à 1024) : −39 à −46 % de débit avec
  l'iGPU, −50 % avec l'encodeur CPU 8 fils (mesures bruitées : 3 requêtes, spéculatif). L'iGPU pèse autant que le CPU (bande passante
  mémoire et enveloppe thermique partagées) mais deux fois moins longtemps.

## Équivalence (outils/banc.py compare ; référence = strata-vision CPU, identique à la référence float32 de Strata à 1e-5 près)

| budget | images | cos moyen | cos min (pire jeton) | écart relatif max |
|---|---|---|---|---|
| 300 | 12 | 0,99998 | 0,9957 | 1,7 % |
| 1024 | 6 | 0,99993 | 0,915 (un jeton, 04_formes) | 1,9 % |
| 1600 | 6 | 0,99993 | 0,971 | 2,3 % |

Même nombre de jetons et même grille partout. L'écart résiduel vient du graphe mtmd lui-même (ggml **CPU** vs Strata : même ordre
d'écart, 2,4 % sur le dégradé) et pas du F16 de l'iGPU (F16 désactivé : mêmes chiffres). Sans accumulateurs F32 : cos moyen 0,989.

## Optimisation AMD (11/12 soir) — « le kernel est-il optimal ? »

Machine : Vega 8 (Renoir, gfx90c, 8 CU, wave64), horloge lue 2 000 MHz stable en charge (hwmon, 72–79 °C) → pic **2,05 TFLOPS FP32**,
4,1 TFLOPS FP16 empaqueté. RADV n'expose ni unités matricielles (coopmat) ni `VK_VALVE_shader_mixed_float_dot_product` : avec
accumulateur F32 (obligatoire pour l'équivalence), le plafond est 2,05 TFLOPS. DDR4-3200 double canal = 51 Go/s théoriques.
Tour Qwen4 : 27 couches, d 1152, FFN 4304, 16 têtes de 72, **attention complète à toutes les couches** (pas de fenêtres),
4 patchs par jeton avant fusion. FLOPs : 300 → 1,10 T (attention 14 %), 1024 → 5,27 T (37 %), 1600 → 9,72 T (47 %).

Profil (GGML_VK_PERF_LOGGER, 06_facture_a, 988 jetons = 3 952 patchs ; ms GPU) :

| opération | départ | % | après | % | rendement après |
|---|---|---|---|---|---|
| FLASH_ATTN_EXT (27×) | 4 002 | 47 % | 3 749 | 50 % | ~515 GFLOPS = 25 % du pic |
| MUL_MAT ffn_down | 1 619 | 19 % | 959 | 13 % | 650 → 1 100 GFLOPS |
| MUL_MAT ffn_up | 980 | 12 % | 935 | 12 % | ~1 130 GFLOPS = 55 % |
| MUL_MAT attn_qkv | 781 | 9 % | 752 | 10 % | ~1 120 GFLOPS |
| MUL_MAT attn_out + fusion + patchs | 330 | 4 % | 323 | 4 % | ~1 070 GFLOPS |
| ADD (222×, biais + résidus + biais LN) | 422 | 5 % | 419 | 6 % | ~29 Go/s (≈ 75 % du débit pratique) |
| ROPE, GELU, MUL, NORM, CPY, CONT, UPSCALE | 380 | 4 % | 373 | 5 % | limité par la mémoire |
| **total** | **8 513** | | **7 509** | | 700 GFLOPS moyens = 34 % du pic |

Hors GPU : préparation CPU 25–60 ms (PNG) à 140 ms (JPEG 300 dpi), écart tour − somme GPU ≈ 60 ms (soumissions, copies) : < 1 %.

Verdict : les produits matriciels sont corrects pour du GLSL sans unités matricielles (~55 % du pic, le reste = chargements
mémoire partagée, conversions F16→F32) ; **l'attention ne l'est pas** (shader scalaire générique, 25 % du pic, tête de 72 qui force
des petits blocs) ; les opérations élémentaires sont au débit mémoire (gain possible seulement par fusion).

Essais (1 image à 1024 sauf mention ; cos contre cpu8 ; détails dans mesures.jsonl, lecteurs `essai-*`, `ab-*`) :

| essai | tour | équivalence | verdict |
|---|---|---|---|
| départ (lib d'origine, mmproj F16) | 8 584 ms (journal perf.) | 0,999993 / 0,34 % | |
| FFN complétées 4352 | −560 ms | identique bit à bit | **gardé** |
| flash attention coupée | +1,9 s (KQ/KQV F32 ~420 GFLOPS + softmax 1,3 s) | meilleure (0,15 %) | écarté |
| accumulateur F16 sur qkv/out/up seulement | (bruité) | cos 0,99926, 3,4 % | écarté |
| mmproj Q8_0 | ±0 (~1 020 GFLOPS) | cos 0,99974, 1,9 % | écarté |
| FA : blocs Br 4/16/32, Bc 16/32/64/128, K en mémoire partagée, wg 128 | Bc=32 : FA −6 % ; le reste nul ou pire ; certaines combinaisons donnent des résultats faux (le shader ne les supporte pas) | | **Bc=32 gardé** |
| tuiles 128×128 sur GCN (désactivées d'office sans coopmat) | −1 à −4 % sur les produits | identique | **gardé** |
| attention en accumulateur F16 (`--prec fa16`, lecteur vk16opt-fa16) | −4 % (7,47 s vs 7,85 au banc) | cos moy 0,99992 (≥ 0,9999) mais erreur ×2 sur certaines images | option, **pas par défaut** |
| UMA : GGML_VK_PREFER_HOST_MEMORY | ±0 | | écarté (tout est déjà en GTT, même DRAM) |
| fusion désactivée / stream-K forcé ou coupé | ±0 | | rien à gagner |
| recouvrement préparation CPU / iGPU | non fait : 0,5–1,8 % et seulement si plusieurs images attendent | | écarté |
| GGML_VK_MAX_NODES_PER_SUBMIT > 1 | non essayé : l'écart tour − somme GPU est < 1 %, donc le +8 % noté plus haut venait d'ailleurs (probablement mesa 26.2.6 → 26.3.1 installé à 21:25:52, entre les deux séries) | | gardé à 1 (risque de remise à zéro) |

Résultat (A/B alterné dans la même session, tour seule, mesa 26.3.1) :

| budget | départ | optimisé | gain | CPU 8 fils |
|---|---|---|---|---|
| 300 (280 jetons) | 1 578 ms | 1 414 ms | −10 % | 2 344 |
| 1024 (988) | 8 320 ms | 7 544 ms | −9 % | 16 434 |
| 1600 (1 551) | 16 572 ms | 15 180 ms | −8 % | 34 532 |

Au banc complet (lecteur `vk16opt`, temps protocole avec préparation et écriture) : médianes 1 462 / 7 853 / 15 426 ms ; départ
remesuré le même soir (`vk16-base`) : 1 024 jetons 8 340 ms. Équivalence inchangée : 300 cos moy 0,99998 (min 0,9967),
1024 0,99993 (min 0,9126, le même jeton de 04_formes), 1600 0,99993 (min 0,955).
Les 9,1 s / 17,5 s de l'après-midi étaient mesurés avec mesa 26.2.6 ; le même programme donne 8,3 s avec 26.3.1.

Marge restante et coût :
- **Attention** (50 % du temps, 25 % du pic) : un shader d'attention écrit pour GCN (blocs 64 requêtes × 64 clés, K/V en mémoire
  partagée, tuile 4×4 par fil, F32) pourrait viser ~50 % du pic → ≈ −1,8 s à 1024 (−24 %), ≈ −5 s à 1600. Coût : plusieurs jours
  (shader + intégration dans la copie locale + validation), à maintenir hors de llama.cpp.
- **Produits matriciels** (40 %) : réglage fin de tuiles/registres pour GCN → peut-être 65–70 % du pic, ≈ −0,6 s à 1024. Coût : 1–2 jours
  d'essais, gain incertain.
- **Élémentaires** (10 %) : fusion biais→produit et norme+mul+add → ≈ −0,3 s. Coût : modifications de ggml-vulkan.
- Attention F16 : −4 % tout de suite, au prix d'une erreur doublée (option `--prec fa16`).
- Plafond physique : à 2,05 TFLOPS, 5,27 TFLOP ne descendent pas sous ~2,6 s à 1024 ; ~5 s réalistes au mieux.

État système le 11/12 22 h : mesa 26.3.1 installé et chargé par nos processus ; Xorg démarré il y a 24 jours garde l'ancienne
version en mémoire (non vérifiable sans droits) ; noyau en cours 6.18.60 (6.18.67 installé, pas redémarré) ; pilote NVIDIA :
modules 615.78 chargés, outils 620.85 installés (`nvidia-smi` refusé par le noyau) — sans effet ici, à savoir pour la prod.
`gpu_busy_percent` de l'iGPU affiche 99 % et 2 000 MHz même au repos depuis la remise à zéro de 21:25 (aucun client visible ne
consomme de temps GPU) : compteur probablement faussé ; à revérifier après redémarrage. Aucune remise à zéro pendant ces essais
(journal noyau vérifié avant/après chaque série, ~25 encodages à 1024 et 8 à 1600).

## Incident (à connaître)

Au budget 1600 avec les soumissions Vulkan par défaut, **une remise à zéro de l'iGPU** (journal noyau 21:25:47 : « ring comp_1.1.0
timeout … Process Xorg », MODE2 reset réussi, notre contexte « innocent »). L'iGPU porte l'écran (eDP-1, Xorg/XFCE) : la session a
survécu. Avec 1 nœud par soumission : 4 + 6 + 6 images à 1600/1024 et la boucle d'impact sans aucune remise à zéro (+8 % de temps).
Cause exacte non établie (une tâche de calcul de Xorg affamée ?), donc risque réduit, pas exclu.

## Brancher en prod (préparé, PAS appliqué)

`python3 prod/appliquer.py` (aperçu) puis `--ecrire [--budget 1024]` et `systemctl --user restart agent-local-modele.service`
à un moment calme. Section vision : exe strata-vision-radeon-igpu (lié à build-llama-vk-patch), mmproj F16 à FFN 4352, `gpu: false` (aucune VRAM demandée à la RTX), `elastic: true`
(démarré à la 1re image, relancé s'il est mort, arrêté après 10 min), `env` GGML_VK_MAX_NODES_PER_SUBMIT=1,
GGML_VK_FA_SCALAR=0,32,0,0,0, GGML_VK_AMD_MM_L=1 (défauts du programme, écrits pour être visibles).
Vérifié avec la classe `Vision` de serve/server.py hors service : démarrage, 2 images à 1024 (8,6 s), cache, relance après mort, arrêt (config d'avant l'optimisation ; protocole inchangé, la nouvelle passe le banc).
Retour : `prod/retour.sh` (remet `.avant-igpu`) puis le même redémarrage. Penser à la description du service (« encodeur CPU »).

## Banc compta (à faire après le branchement)

Ensembles de outils_banc/ensembles_extraction.json (graine 20261211) : réglage 60, validation 40, test 66 — **le test gelé est déjà
évalué** (banc_qwen.py refuse toute nouvelle variante dessus).
1. Le budget est côté serveur : ajouter dans `VARIANTES` des étiquettes `complet-1024`, `pretraitement-1024` (mêmes options que
   `complet` / `pretraitement`) ; les résultats 300 existants servent de base.
2. Prod sur iGPU à 1024 → `python -m outils_banc.banc_qwen reglage --variantes pretraitement-1024 complet-1024`.
3. Si 1024 gagne et que le temps reste acceptable, idem à 1600 (`--budget 1600`, redémarrage) sur le réglage.
4. Budget retenu → validation (40) une fois. Le test gelé ne se relance pas : décider sur validation, ou geler un nouveau test
   avec des documents nouveaux.
Temps à prévoir : ~7,7 s par page à 1024 (~15,3 s à 1600) contre ~2,4 s aujourd'hui, multiplié par les pages (PAGES_LOCAL) et les
relectures ; plus le préremplissage du modèle texte (3× plus de jetons d'image).
