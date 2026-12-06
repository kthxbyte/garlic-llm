// Referencia en el PC con el fork de llama.cpp (PrismML, PQ2_0).
// Carga el GGUF de Bonsai, tokeniza un prompt, evalua y vuelca:
//   - los ids de token del prompt (para reproducirlo en la consola),
//   - unos tensores intermedios elegidos por nombre (capas 0..N),
//   - los logits del ultimo token (top-12).
// Uso: llama-ref.exe modelo.gguf "texto del prompt"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char * kWant[] = {
    "linear_attn_qkv_mixed-0", "conv_output_raw-0", "conv_output_silu-0",
    "q_conv_predelta-0", "k_conv_predelta-0", "v_conv_predelta-0", "qk_conv_l2-0",
    "beta-0", "alpha-0", "z-0", "final_output-0", "linear_attn_out-0",
    "attn_norm-0", "attn_residual-0", "ffn_out-0", "l_out-0", "l_out-1", "result_norm", "result_output",
};
static FILE * g_dump = nullptr;

static bool cb_eval(struct ggml_tensor * t, bool ask, void *) {
    if (ask) return true;                       // pedimos todos; filtramos al volcar
    if (t->type != GGML_TYPE_F32) return true;
    for (const char * w : kWant) {
        if (strcmp(t->name, w) != 0) continue;
        const float * d = (const float *) t->data;
        if (!d) break;
        // los tensores con vista (q_conv_predelta, k_conv_predelta...) NO son contiguos:
        // hay que recorrerlos con sus strides o se vuelca memoria de otro tensor
        const size_t es = ggml_element_size(t);
        const int64_t ne0 = t->ne[0], ne1 = t->ne[1], ne2 = t->ne[2], ne3 = t->ne[3];
        std::vector<float> tmp((size_t) (ne0 * ne1 * ne2 * ne3));
        size_t k = 0;
        for (int64_t i3 = 0; i3 < ne3; i3++)
        for (int64_t i2 = 0; i2 < ne2; i2++)
        for (int64_t i1 = 0; i1 < ne1; i1++)
        for (int64_t i0 = 0; i0 < ne0; i0++)
            tmp[k++] = *(const float *) ((const char *) d + i0 * es + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
        std::fprintf(g_dump, "T %-24s ne=[%ld,%ld,%ld,%ld]%s :", t->name,
                (long) ne0, (long) ne1, (long) ne2, (long) ne3,
                ggml_is_contiguous(t) ? "" : " VIEW");
        for (int64_t i = 0; i < std::min<int64_t>(ne0, 32); i++) std::fprintf(g_dump, " %.6f", (double) tmp[i]);
        std::fprintf(g_dump, "\n");
        std::fflush(g_dump);
        {   // volcado COMPLETO a _refdump/<nombre>.f32
            char path[256];
            std::snprintf(path, sizeof(path), "_refdump/%s.f32", t->name);
            if (FILE * fo = std::fopen(path, "wb")) {
                std::fwrite(tmp.data(), sizeof(float), tmp.size(), fo);
                std::fclose(fo);
            }
        }
        break;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "uso: %s modelo.gguf \"prompt\"\n", argv[0]);
        return 1;
    }
    g_dump = stdout;
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "no se pudo cargar el modelo\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> toks(1024);
    int n = llama_tokenize(vocab, argv[2], (int32_t) strlen(argv[2]), toks.data(), (int32_t) toks.size(), true, true);
    if (n < 0) { toks.resize(-n); n = llama_tokenize(vocab, argv[2], (int32_t) strlen(argv[2]), toks.data(), (int32_t) toks.size(), true, true); }
    toks.resize(n);
    std::fprintf(stdout, "PROMPT %d tokens:", n);
    for (auto tk : toks) std::fprintf(stdout, " %d", tk);
    std::fprintf(stdout, "\n");
    std::fflush(stdout);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 512;
    cp.n_ubatch = 512;
    cp.n_threads = 4;
    cp.cb_eval = cb_eval;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "no se pudo crear el contexto\n"); return 1; }

    llama_batch b = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    if (llama_decode(ctx, b) != 0) { std::fprintf(stderr, "decode fallo\n"); return 1; }

    const float * logits = llama_get_logits_ith(ctx, -1);
    std::vector<int> idx(n_vocab);
    for (int i = 0; i < n_vocab; i++) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 12, idx.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    std::fprintf(stdout, "LOGITS top12:");
    for (int i = 0; i < 12; i++) std::fprintf(stdout, " %d:%.4f", idx[i], (double) logits[idx[i]]);
    std::fprintf(stdout, "\n");

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
