#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

extern "C" {

typedef struct OxideMoeCallbacks {
    void * user_data;
    void (*on_probs)(void * user_data, int32_t layer, const float * probs, int32_t n_expert, int32_t n_tokens);
    bool (*on_topk)(void * user_data, int32_t layer, int32_t * topk_ids, int32_t n_used, int32_t n_tokens);
    // kind: 0 = gate, 1 = up, 2 = down
    void (*on_expert_tensor)(void * user_data, int32_t layer, int32_t kind, void * base_ptr,
                             uint64_t stride_bytes, uint64_t total_bytes);
    llama_external_moe_fn on_external_moe;
} OxideMoeCallbacks;

typedef struct OxideGenStats {
    int32_t n_prompt;
    int32_t n_gen;
    double pp_ms;
    double tg_ms;
} OxideGenStats;

} // extern "C"

static void oxide_ensure_ggml_initialized() {
    static std::once_flag once;
    std::call_once(once, []() {
        struct ggml_init_params params = {
            /*.mem_size   =*/ 0,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ false,
        };
        struct ggml_context * ctx = ggml_init(params);
        if (ctx) {
            ggml_free(ctx);
        }
    });
}

extern "C" bool oxide_ggml_dequantize_row(int32_t ttype, const void * src, float * dst, int64_t k) {
    if (!src || !dst || k <= 0) {
        return false;
    }
    oxide_ensure_ggml_initialized();
    ggml_type_traits_t traits = ggml_internal_get_type_traits(static_cast<enum ggml_type>(ttype));
    if (!traits.to_float) {
        return false;
    }
    traits.to_float(src, dst, k);
    return true;
}

struct OxideEngine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    OxideMoeCallbacks cbs{};
    std::string cpu_moe_regex;
    std::vector<llama_model_tensor_buft_override> overrides;
    std::vector<float> probs_buf;
    std::vector<int32_t> topk_buf;
    std::unordered_set<const void *> seen_tensors;
    int32_t external_moe_first_layer = -1;
};

static bool oxide_parse_expert_tensor_name(const char * name, int32_t & layer, int32_t & kind) {
    if (!name || std::strncmp(name, "blk.", 4) != 0) {
        return false;
    }
    char * end = nullptr;
    const long parsed = std::strtol(name + 4, &end, 10);
    if (end == name + 4 || parsed < 0 || *end != '.') {
        return false;
    }
    if (std::strstr(name, "ffn_gate_exps") != nullptr) {
        kind = 0;
    } else if (std::strstr(name, "ffn_up_exps") != nullptr) {
        kind = 1;
    } else if (std::strstr(name, "ffn_down_exps") != nullptr) {
        kind = 2;
    } else {
        return false;
    }
    layer = static_cast<int32_t>(parsed);
    return true;
}

static int oxide_cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    const char * name = t->name;
    OxideEngine * eng = static_cast<OxideEngine *>(user_data);

    if (ask) {
        if (std::strncmp(name, "ffn_moe_probs-", 14) == 0) {
            if (eng && eng->external_moe_first_layer >= 0) {
                const int32_t layer = static_cast<int32_t>(std::strtol(name + 14, nullptr, 10));
                if (layer < eng->external_moe_first_layer) {
                    return 0;
                }
            }
            return 1;
        }
        if (std::strncmp(name, "ffn_moe_topk-", 13) == 0) {
            if (eng && eng->external_moe_first_layer >= 0) {
                const int32_t layer = static_cast<int32_t>(std::strtol(name + 13, nullptr, 10));
                if (layer < eng->external_moe_first_layer) {
                    return 0;
                }
            }
            return 1;
        }
        if (eng && eng->external_moe_first_layer < 0 && t->op == GGML_OP_MUL_MAT_ID && t->src[0] != nullptr) {
            const void * data = t->src[0]->data;
            if (data != nullptr && eng->seen_tensors.count(data) == 0) {
                return 1;
            }
        }
        return 0;
    }

    if (eng && t->op == GGML_OP_MUL_MAT_ID && t->src[0] != nullptr) {
        struct ggml_tensor * w = t->src[0];
        if (w->data != nullptr && eng->seen_tensors.insert(w->data).second) {
            if (w->buffer && ggml_backend_buffer_is_host(w->buffer) && eng->cbs.on_expert_tensor) {
                int32_t layer = -1;
                int32_t kind = -1;
                if (oxide_parse_expert_tensor_name(w->name, layer, kind)) {
                    eng->cbs.on_expert_tensor(eng->cbs.user_data, layer, kind,
                                              w->data,
                                              static_cast<uint64_t>(w->nb[2]),
                                              static_cast<uint64_t>(ggml_nbytes(w)));
                }
            }
        }
        return 1;
    }

    const bool is_probs = std::strncmp(name, "ffn_moe_probs-", 14) == 0;
    const bool is_topk = !is_probs && std::strncmp(name, "ffn_moe_topk-", 13) == 0;
    if (!is_probs && !is_topk) {
        return 1;
    }

    if (!eng) {
        return 1;
    }

    const char * layer_str = name + (is_probs ? 14 : 13);
    const int32_t layer = static_cast<int32_t>(std::strtol(layer_str, nullptr, 10));

    const size_t count = static_cast<size_t>(t->ne[0]) * static_cast<size_t>(t->ne[1]);
    if (count == 0) {
        return 1;
    }

    if (is_probs) {
        if (t->type != GGML_TYPE_F32 || !eng->cbs.on_probs) {
            return 1;
        }
        eng->probs_buf.resize(count);
        ggml_backend_tensor_get(t, eng->probs_buf.data(), 0, count * sizeof(float));
        eng->cbs.on_probs(eng->cbs.user_data, layer, eng->probs_buf.data(),
                          static_cast<int32_t>(t->ne[0]), static_cast<int32_t>(t->ne[1]));
    } else {
        if (t->type != GGML_TYPE_I32 || !eng->cbs.on_topk) {
            return 1;
        }
        eng->topk_buf.resize(count);
        ggml_backend_tensor_get(t, eng->topk_buf.data(), 0, count * sizeof(int32_t));
        const bool changed = eng->cbs.on_topk(eng->cbs.user_data, layer, eng->topk_buf.data(),
                                              static_cast<int32_t>(t->ne[0]), static_cast<int32_t>(t->ne[1]));
        if (changed) {
            ggml_backend_tensor_set(t, eng->topk_buf.data(), 0, count * sizeof(int32_t));
        }
    }
    return 1;
}

extern "C" OxideEngine * oxide_engine_create(const char * model_path,
                                             const char * cpu_moe_regex,
                                             int32_t n_gpu_layers,
                                             int32_t n_ctx,
                                             int32_t n_threads,
                                             bool use_mmap,
                                             bool defer_experts,
                                             int32_t external_moe_first_layer,
                                             OxideMoeCallbacks cbs) {
    if (!model_path || model_path[0] == '\0') {
        return nullptr;
    }

    try {
        llama_backend_init();

        OxideEngine * eng = new OxideEngine();
        eng->cbs = cbs;
        eng->external_moe_first_layer = external_moe_first_layer;

        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = n_gpu_layers;
        mparams.use_mmap = use_mmap;
        mparams.defer_experts = defer_experts;
        mparams.max_ctx_size = static_cast<uint32_t>(n_ctx);
        mparams.fit = false;
        mparams.flash_attn = true;
        mparams.repack_tensors = false;
        mparams.merge_up_gate_exps = false;
        mparams.external_moe_first_layer = external_moe_first_layer;

        if (cpu_moe_regex && cpu_moe_regex[0] != '\0') {
            eng->cpu_moe_regex = cpu_moe_regex;
            eng->overrides.push_back({eng->cpu_moe_regex.c_str(), ggml_backend_cpu_buffer_type()});
            eng->overrides.push_back({nullptr, nullptr});
            mparams.tensor_buft_overrides = eng->overrides.data();
        }

        eng->model = llama_model_load_from_file(model_path, mparams);
        if (!eng->model) {
            delete eng;
            return nullptr;
        }

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(n_ctx);
        cparams.n_batch = 128;
        cparams.n_ubatch = 128;
        cparams.n_threads = static_cast<uint32_t>(n_threads);
        cparams.n_threads_batch = static_cast<uint32_t>(n_threads);
        cparams.flash_attn = true;
        // When external_moe_first_layer >= 0, router nudging runs directly inside
        // external_moe_fn with zero GPU syncs; disabling cb_eval unlocks CUDA Graph
        // capture on all GPU-resident layers (0..external_moe_first_layer-1)!
        if (external_moe_first_layer < 0) {
            cparams.cb_eval = oxide_cb_eval;
            cparams.cb_eval_user_data = eng;
        } else {
            cparams.cb_eval = nullptr;
            cparams.cb_eval_user_data = nullptr;
        }
        cparams.external_moe_fn = cbs.on_external_moe;
        cparams.external_moe_user_data = cbs.user_data;

        eng->ctx = llama_init_from_model(eng->model, cparams);
        if (!eng->ctx) {
            llama_free_model(eng->model);
            delete eng;
            return nullptr;
        }

        return eng;
    } catch (...) {
        return nullptr;
    }
}

extern "C" void oxide_engine_destroy(OxideEngine * eng) {
    if (!eng) {
        return;
    }
    if (eng->ctx) {
        llama_free(eng->ctx);
    }
    if (eng->model) {
        llama_free_model(eng->model);
    }
    delete eng;
}

static llama_token oxide_argmax(const float * logits, int32_t n_vocab) {
    if (!logits || n_vocab <= 0) {
        return 0;
    }
    int32_t best = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best = i;
        }
    }
    return best;
}

extern "C" int32_t oxide_engine_generate(OxideEngine * eng,
                                         const char * prompt,
                                         int32_t max_tokens,
                                         void (*on_piece)(void * ud, const char * ptr, int32_t len),
                                         void * ud,
                                         OxideGenStats * stats) {
    if (!eng || !eng->model || !eng->ctx || !prompt) {
        return -1;
    }
    if (stats) {
        stats->n_prompt = 0;
        stats->n_gen = 0;
        stats->pp_ms = 0.0;
        stats->tg_ms = 0.0;
    }

    try {
        llama_kv_cache_clear(eng->ctx);

        const int32_t prompt_len = static_cast<int32_t>(std::strlen(prompt));
        std::vector<llama_token> tokens(static_cast<size_t>(prompt_len) + 8);
        int32_t n_prompt = llama_tokenize(eng->model, prompt, prompt_len,
                                          tokens.data(), static_cast<int32_t>(tokens.size()),
                                          true, true);
        if (n_prompt < 0) {
            tokens.resize(static_cast<size_t>(-n_prompt));
            n_prompt = llama_tokenize(eng->model, prompt, prompt_len,
                                      tokens.data(), static_cast<int32_t>(tokens.size()),
                                      true, true);
        }
        if (n_prompt <= 0) {
            return -2;
        }
        tokens.resize(static_cast<size_t>(n_prompt));

        const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(eng->ctx));
        if (n_prompt > n_ctx) {
            return -4;
        }

        const int32_t max_batch = std::max<int32_t>(1, std::min<int32_t>(512, n_ctx));
        llama_batch batch = llama_batch_init(max_batch, 0, 1);

        auto pp_start = std::chrono::steady_clock::now();
        int32_t pos = 0;
        while (pos < n_prompt) {
            const int32_t chunk = std::min<int32_t>(max_batch, n_prompt - pos);
            batch.n_tokens = chunk;
            for (int32_t i = 0; i < chunk; ++i) {
                batch.token[i] = tokens[static_cast<size_t>(pos + i)];
                batch.pos[i] = pos + i;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (pos + i == n_prompt - 1) ? 1 : 0;
            }
            const int32_t rc = llama_decode(eng->ctx, batch);
            if (rc != 0) {
                llama_batch_free(batch);
                return -3;
            }
            pos += chunk;
        }
        auto pp_end = std::chrono::steady_clock::now();

        const llama_vocab * vocab = llama_model_get_vocab(eng->model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        const float * logits = llama_get_logits_ith(eng->ctx, -1);
        if (!logits) {
            llama_batch_free(batch);
            return -5;
        }

        llama_token cur = oxide_argmax(logits, n_vocab);
        std::vector<char> piece(256);
        int32_t n_gen = 0;

        auto tg_start = std::chrono::steady_clock::now();
        for (int32_t i = 0; i < max_tokens; ++i) {
            if (llama_vocab_is_eog(vocab, cur)) {
                break;
            }

            int32_t plen = llama_token_to_piece(eng->model, cur, piece.data(),
                                                static_cast<int32_t>(piece.size()), 0, false);
            if (plen < 0) {
                piece.resize(static_cast<size_t>(-plen));
                plen = llama_token_to_piece(eng->model, cur, piece.data(),
                                            static_cast<int32_t>(piece.size()), 0, false);
            }
            if (plen > 0 && on_piece) {
                on_piece(ud, piece.data(), plen);
            }
            ++n_gen;

            if (i + 1 >= max_tokens) {
                break;
            }
            if (n_prompt + n_gen > n_ctx) {
                break;
            }

            batch.n_tokens = 1;
            batch.token[0] = cur;
            batch.pos[0] = n_prompt + n_gen - 1;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;

            const int32_t rc = llama_decode(eng->ctx, batch);
            if (rc != 0) {
                llama_batch_free(batch);
                return -6;
            }
            logits = llama_get_logits_ith(eng->ctx, -1);
            if (!logits) {
                llama_batch_free(batch);
                return -5;
            }
            cur = oxide_argmax(logits, n_vocab);
        }
        auto tg_end = std::chrono::steady_clock::now();

        llama_batch_free(batch);

        if (stats) {
            stats->n_prompt = n_prompt;
            stats->n_gen = n_gen;
            stats->pp_ms = std::chrono::duration<double, std::milli>(pp_end - pp_start).count();
            stats->tg_ms = std::chrono::duration<double, std::milli>(tg_end - tg_start).count();
        }
        return 0;
    } catch (...) {
        return -7;
    }
}
