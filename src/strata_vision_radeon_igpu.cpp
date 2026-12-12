// strata-vision-radeon-igpu : le lecteur d'images de Strata (même protocole, même fichier) sur l'iGPU AMD via llama.cpp/mtmd + ggml Vulkan.
//
//   strata-vision-radeon-igpu --mmproj <mmproj.gguf> --model <modèle texte .gguf> [--threads N] [--max-tokens N] [--min-tokens N]
//                    [--vk-device N | --cpu] [--flash-attn auto|on|off] [--prec defaut|mm|tout]  (défaut : tout = accumulateurs F32)
//                    [--no-warmup] [--quiet]
//   strata-vision-radeon-igpu --list-devices      (liste les GPU Vulkan vus ; code 0 si un iGPU est utilisable)
//   (--gpu, --tower, --flash-attn et --no-warmup de strata-vision sont acceptés : server.py peut les passer)
//
// Protocole (identique à tools/vision/own/own_reader.h de Strata) :
//   au démarrage « READY <n_embd> mtmd-vk » (ou « ERR ... ») ; puis par ligne « ENC <image> <sortie> » -> « OK <n> <nx> <ny> <ms> » ou « ERR ... » ;
//   « QUIT » termine.  Sortie : int32 {0x31455653 'SVE1', n, nx, ny, n_embd} puis float32 [n][n_embd], la ligne i en x = i % nx, y = i / nx
//   (grille après fusion 2x2, 1 jeton = 32x32 px).  Aucun jeton de début/fin d'image dans le fichier : le moteur les ajoute.
//
// Pixels : la préparation de Strata (strata_prep/, copiée de strata-0228 : stb_image, smart_resize Qwen2-VL, bicubique exact Pillow,
// remplissage centré) donne l'image exacte que la tour de Strata voit ; mtmd la reçoit déjà à sa taille (sa propre mise à l'échelle est alors une
// simple copie, vérifié par le nombre de jetons).  Seule la tour (ViT + fusion) tourne dans ggml.
//
// Sécurité RTX : par défaut seul le pilote Vulkan RADV est chargé (VK_DRIVER_FILES = l'ICD radeon), le pilote NVIDIA n'est jamais ouvert ;
// le périphérique choisi doit être un iGPU, sinon le programme refuse de démarrer.
#include "image_prep.h"
#include "vit_geometry.h"

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

int fail(const std::string& msg, int code) {
    std::printf("ERR %s\n", msg.c_str());
    std::fflush(stdout);
    return code;
}

bool quiet_logs = false;
void log_cb(ggml_log_level level, const char* text, void*) {
    if (quiet_logs && level < GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) return;
    std::fputs(text, stderr);   // jamais sur stdout : c'est le canal du protocole
}

// Précision : sur un GPU sans unités matricielles (Vega/Renoir), ggml Vulkan accumule les produits F16 en F16 quand le graphe ne demande
// rien (mtmd ne demande rien) : écart net avec la tour CPU (cos moyen 0,989, min 0,22 mesurés).  Le rappel d'évaluation du planificateur voit
// chaque nœud avant le calcul : on y demande un accumulateur F32 pour MUL_MAT et FLASH_ATTN_EXT, et on répond « pas besoin de voir le
// résultat » (false), donc le graphe n'est pas découpé.
int prec_mode = 2;   // 0 : rien (défaut ggml), 1 : accumulateur F32 pour MUL_MAT, 2 : MUL_MAT + FLASH_ATTN_EXT
std::vector<long> prec_f16_k;   // --prec-f16-k : produits dont la profondeur k (ne00) est dans la liste laissés en accumulateur F16 (essais)
bool prec_cb(ggml_tensor* t, bool ask, void*) {
    if (!ask) return true;
    if ((t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) && t->src[0] &&
        std::find(prec_f16_k.begin(), prec_f16_k.end(), (long) t->src[0]->ne[0]) != prec_f16_k.end()) return false;
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) ggml_prec_set_acc(t, GGML_PREC_F32);
    else if (t->op == GGML_OP_FLASH_ATTN_EXT && prec_mode == 2) ggml_prec_set_acc(t, GGML_PREC_F32);
    else if (t->op == GGML_OP_FLASH_ATTN_EXT && prec_mode == 3) ggml_prec_set_acc(t, GGML_PREC_F16);   // essai : attention en F16
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    using clock = std::chrono::steady_clock;
    const auto load_t0 = clock::now();
    std::string mmproj, model;
    int threads = 8, max_tokens = 0, min_tokens = 0, vk_device = -1;
    bool cpu = false, warmup = true, list_only = false;
    std::string fa = "auto";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());
        else if (a == "--vk-device") vk_device = std::atoi(next().c_str());
        else if (a == "--cpu") cpu = true;
        else if (a == "--flash-attn") fa = next();
        else if (a == "--prec") { const std::string v = next(); prec_mode = v == "defaut" ? 0 : v == "mm" ? 1 : v == "fa16" ? 3 : 2; }
        else if (a == "--prec-f16-k") { std::string v = next(); for (char* q = v.data(); *q;) { prec_f16_k.push_back(std::strtol(q, &q, 10)); if (*q == ',') ++q; else break; } }
        else if (a == "--gpu") {}
        else if (a == "--tower") next();
        else if (a == "--quiet") quiet_logs = true;
        else if (a == "--no-warmup") warmup = false;
        else if (a == "--list-devices") list_only = true;
        else if (a == "--version") { std::printf("strata-vision-radeon-igpu\n"); return 0; }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!list_only && (mmproj.empty() || model.empty())) {
        std::fprintf(stderr, "usage: strata-vision-radeon-igpu --mmproj <mmproj.gguf> --model <text model .gguf> [--threads N] [--max-tokens N] [--vk-device N | --cpu]\n"
                             "       strata-vision-radeon-igpu --list-devices\n");
        return 2;
    }
    // la RTX ne doit jamais être touchée : seul l'ICD RADV est chargé (sauf si l'appelant a déjà choisi ses pilotes)
    // (nom du fichier ICD selon la distribution : radeon_icd.json sur Arch, radeon_icd.x86_64.json sur Debian/Ubuntu/Fedora)
    const char* icd = std::getenv("STRATA_VK_ICD");
    if (!icd) {
        for (const char* c : {"/usr/share/vulkan/icd.d/radeon_icd.json", "/usr/share/vulkan/icd.d/radeon_icd.x86_64.json",
                              "/etc/vulkan/icd.d/radeon_icd.json", "/etc/vulkan/icd.d/radeon_icd.x86_64.json"})
            if (FILE* f = std::fopen(c, "r")) { std::fclose(f); icd = c; break; }
        if (!icd) std::fprintf(stderr, "strata-vision-radeon-igpu: RADV driver file (radeon_icd*.json) not found, letting the Vulkan loader choose; "
                                       "only an integrated GPU will be accepted\n");
    }
    if (icd && !std::getenv("VK_DRIVER_FILES") && !std::getenv("VK_ICD_FILENAMES"))
        setenv("VK_DRIVER_FILES", icd, 1);
    setenv("CUDA_VISIBLE_DEVICES", "-1", 1);
    // un nœud par soumission : l'iGPU porte aussi l'écran (Xorg) ; au budget 1600 une remise à zéro du GPU (amdgpu « ring comp_1.1.0 timeout »,
    // contexte Xorg) a eu lieu avec les soumissions par défaut, aucune avec 1 nœud par soumission (+8 % de temps)
    setenv("GGML_VK_MAX_NODES_PER_SUBMIT", "1", 0);
    // réglages de la copie locale de ggml-vulkan (build-llama-vk-patch, patches/ggml-vulkan-gcn.patch ; ignorés par un ggml d'origine) :
    // attention scalaire en blocs de 32 colonnes K/V (Br par défaut), tuiles 128x128 des produits matriciels sur GCN.  Voir NOTES.md.
    setenv("GGML_VK_FA_SCALAR", "0,32,0,0,0", 0);
    setenv("GGML_VK_AMD_MM_L", "1", 0);

    llama_log_set(log_cb, nullptr);
    mtmd_log_set(log_cb, nullptr);

    // géométrie et préparation de Strata (strata_prep/)
    strata_vit::Gguf gg;
    strata_vit::VitGeometry geo;
    std::string err;
    if (!list_only && (!gg.open(mmproj, err) || !strata_vit::vit_geometry_from_gguf(gg, geo, err)))
        return fail("cannot load the vision encoder " + mmproj + " (" + err + ")", 1);

    // le périphérique : un iGPU Vulkan (jamais un GPU discret), ou le CPU de ggml (--cpu, pour comparer)
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    if (!cpu || list_only) {
        int k = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const auto t = ggml_backend_dev_type(d);
            if (t != GGML_BACKEND_DEVICE_TYPE_GPU && t != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
            std::fprintf(list_only ? stdout : stderr, "strata-vision-radeon-igpu: device %d: %s (%s)%s\n", k, ggml_backend_dev_name(d), ggml_backend_dev_description(d),
                         t == GGML_BACKEND_DEVICE_TYPE_IGPU ? " integrated GPU" : " discrete GPU");
            if ((vk_device < 0 && t == GGML_BACKEND_DEVICE_TYPE_IGPU && !dev) || vk_device == k) dev = d;
            ++k;
        }
        if (list_only) {
            const bool ok = dev && !std::strstr(ggml_backend_dev_description(dev), "NVIDIA");
            std::printf(ok ? "OK integrated GPU usable: %s\n" : "ERR no integrated GPU usable%s\n", ok ? ggml_backend_dev_description(dev) : "");
            return ok ? 0 : 3;
        }
        if (!dev) return fail("no integrated GPU found for the picture reader (Vulkan)", 3);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_IGPU || std::strstr(ggml_backend_dev_description(dev), "NVIDIA"))
            return fail(std::string("refused: ") + ggml_backend_dev_description(dev) + " is not the integrated GPU", 3);
    }

    // le vocabulaire du modèle texte seulement (mtmd encadre l'image de <|vision_start|> ... <|vision_end|> en jetons texte)
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model* lm = llama_model_load_from_file(model.c_str(), mp);
    if (!lm) return fail("cannot read the vocabulary of " + model, 1);

    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = !cpu;
    cp.device = dev;
    cp.print_timings = false;
    cp.n_threads = threads;
    cp.flash_attn_type = fa == "on" ? LLAMA_FLASH_ATTN_TYPE_ENABLED : fa == "off" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.warmup = warmup;
    // les limites de mtmd ne doivent jamais retailler l'image préparée : minimum 1 jeton, maximum large (la limite est appliquée ci-dessous)
    cp.image_min_tokens = 1;
    cp.image_max_tokens = std::max(max_tokens > 0 ? max_tokens + max_tokens / 8 : geo.max_tokens, geo.max_tokens);
    cp.batch_max_tokens = cp.image_max_tokens;
    if (prec_mode > 0 && !cpu) {
        cp.cb_eval = prec_cb;
        cp.cb_eval_user_data = nullptr;
    }
    mtmd_context* ctx = mtmd_init_from_file(mmproj.c_str(), lm, cp);
    if (!ctx) return fail("cannot load the vision encoder " + mmproj + " (mtmd)", 1);
    if (!mtmd_support_vision(ctx)) return fail("the mmproj has no vision encoder", 1);
    const int n_embd = geo.out_dim;   // llama_model_n_embd_inp vaut 0 avec vocab_only ; la largeur de sortie du mmproj (2048)
    std::fprintf(stderr, "strata-vision-radeon-igpu: loaded in %.1f s on %s, n_embd %d, limit %d tokens\n",
                 std::chrono::duration<double>(clock::now() - load_t0).count(), cpu ? "the CPU (ggml)" : ggml_backend_dev_description(dev), n_embd,
                 max_tokens);

    std::printf("READY %d mtmd\n", n_embd);
    std::fflush(stdout);

    const int align = geo.align();
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out;
        if (!parse_enc(line, img, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = clock::now();
        strata_vit::ImageU8 src, resized;
        strata_vit::PreparedImage prep;
        if (!strata_vit::image_load_file(img, src, err)) { std::printf("ERR cannot read the image %s\n", img.c_str()); std::fflush(stdout); continue; }
        if (!strata_vit::prepare_image(src, geo, min_tokens, max_tokens, prep, err, &resized)) {
            std::printf("ERR the image could not be preprocessed (%s)\n", err.c_str()); std::fflush(stdout); continue;
        }
        const int nx = resized.w / align, ny = resized.h / align, n_expect = nx * ny;
        if (max_tokens > 0 && n_expect > max_tokens + max_tokens / 8) {
            std::printf("ERR the picture became %d image tokens, over the limit of %d (vision.max_tokens); send a smaller picture or raise the limit\n",
                        n_expect, max_tokens);
            std::fflush(stdout);
            continue;
        }
        const auto t_prep = clock::now();
        mtmd_bitmap* bm = mtmd_bitmap_init((uint32_t) resized.w, (uint32_t) resized.h, resized.rgb.data());
        mtmd_input_chunks* chunks = mtmd_input_chunks_init();
        const std::string marker = mtmd_default_marker();
        mtmd_input_text txt{marker.c_str(), marker.size(), false, true};
        const mtmd_bitmap* bms[1] = {bm};
        int rc = mtmd_tokenize(ctx, chunks, &txt, bms, 1);
        const mtmd_input_chunk* ic = nullptr;
        for (size_t i = 0; rc == 0 && i < mtmd_input_chunks_size(chunks); ++i) {
            const mtmd_input_chunk* c = mtmd_input_chunks_get(chunks, i);
            if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) ic = c;
        }
        std::string e;
        if (rc != 0 || !ic) e = "tokenize failed (" + std::to_string(rc) + ")";
        else if ((int) mtmd_input_chunk_get_n_tokens(ic) != n_expect)
            e = "mtmd gave " + std::to_string(mtmd_input_chunk_get_n_tokens(ic)) + " tokens, " + std::to_string(n_expect) + " expected";
        else if (mtmd_encode_chunk(ctx, ic) != 0) e = "encode failed";
        if (!e.empty()) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bm);
            std::printf("ERR the vision encoder failed (%s)\n", e.c_str());
            std::fflush(stdout);
            // un échec de la tour (pas de la préparation) peut être un contexte Vulkan perdu (remise à zéro du GPU) : on sort, le serveur
            // relance le lecteur à l'image suivante (section vision « elastic ») au lieu de garder un lecteur qui échoue à chaque image
            if (e.rfind("encode failed", 0) == 0) return 4;
            continue;
        }
        const float* rows = mtmd_get_output_embd(ctx);
        const auto t_enc = clock::now();
        FILE* f = std::fopen(out.c_str(), "wb");
        bool ok = f != nullptr;
        if (f) {
            const int32_t hdr[5] = {0x31455653, n_expect, nx, ny, n_embd};
            ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(rows, sizeof(float) * (size_t) n_embd, (size_t) n_expect, f) == (size_t) n_expect;
            std::fclose(f);
        }
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bm);
        if (!ok) { std::printf("ERR cannot write %s\n", out.c_str()); std::fflush(stdout); continue; }
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        if (std::getenv("STRATA_VIT_PROF"))
            std::fprintf(stderr, "vit-prof: preprocessing %.1f ms, tower %.1f ms\n", std::chrono::duration<double, std::milli>(t_prep - t0).count(),
                         std::chrono::duration<double, std::milli>(t_enc - t_prep).count());
        std::printf("OK %d %d %d %.0f\n", n_expect, nx, ny, ms);
        std::fflush(stdout);
    }
    mtmd_free(ctx);
    llama_model_free(lm);
    return 0;
}
