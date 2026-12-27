#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

bool llama_set_draft_input_hidden_state_copy(struct llama_context * ctx, const float * hidden_state, size_t n_floats);
void llama_set_mtp_target_context(struct llama_context * ctx, struct llama_context * target_ctx);

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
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
    llama_external_moe_cuda_fn on_external_moe_cuda;
} OxideMoeCallbacks;

typedef struct OxideGenStats {
    int32_t n_prompt;
    int32_t n_gen;
    double pp_ms;
    double tg_ms;
    int32_t mtp_drafted;
    int32_t mtp_accepted;
    int32_t mtp_rounds;
    double mtp_ms;
    double verify_ms;
    int32_t n_cached;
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

// Quantize `nrows * n_per_row` F32 weights into `dst_ttype` using ik_llama's
// `ggml_quantize_chunk` (which calls `ggml_quantize_init` internally).
// Returns bytes written (>0) on success, or negative error code:
//  -1: invalid args or exception
//  -2: dst_ttype requires an importance matrix (not supported here)
//  -3: invalid block size or n_per_row not divisible by block size
//  -4: dst_cap too small for nrows * ggml_row_size(type, n_per_row)
//  -5: ggml_quantize_chunk returned unexpected byte count
extern "C" int64_t oxide_ggml_quantize_rows(
        int32_t dst_ttype,
        const float * src_f32,
        void * dst,
        int64_t dst_cap,
        int64_t nrows,
        int64_t n_per_row) {
    try {
        if (!src_f32 || !dst || nrows <= 0 || n_per_row <= 0 ||
            dst_ttype < 0 || dst_ttype >= static_cast<int32_t>(GGML_TYPE_COUNT)) {
            return -1;
        }
        oxide_ensure_ggml_initialized();
        const enum ggml_type type = static_cast<enum ggml_type>(dst_ttype);
        if (ggml_quantize_requires_imatrix(type)) {
            return -2;
        }
        const int64_t blck = ggml_blck_size(type);
        if (blck <= 0 || (n_per_row % blck) != 0) {
            return -3;
        }
        const size_t row_bytes = ggml_row_size(type, n_per_row);
        if (row_bytes == 0 ||
            static_cast<size_t>(nrows) > std::numeric_limits<size_t>::max() / row_bytes) {
            return -4;
        }
        const size_t expected = static_cast<size_t>(nrows) * row_bytes;
        if (expected > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
            dst_cap < static_cast<int64_t>(expected)) {
            return -4;
        }
        const size_t written = ggml_quantize_chunk(
            type, src_f32, dst, 0, nrows, n_per_row, nullptr, nullptr);
        return written == expected ? static_cast<int64_t>(written) : -5;
    } catch (...) {
        return -1;
    }
}

struct OxideEngine {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_context * ctx_mtp = nullptr;
    llama_lora_adapter * lora_adapter = nullptr;
    OxideMoeCallbacks cbs{};
    std::string cpu_moe_regex;
    std::vector<llama_model_tensor_buft_override> overrides;
    std::vector<float> probs_buf;
    std::vector<int32_t> topk_buf;
    std::unordered_set<const void *> seen_tensors;
    int32_t external_moe_first_layer = -1;
    int32_t mtp_drafts = 0;
    int32_t prompt_lookup_drafts = 0;
    std::vector<llama_token> last_tokens;

    // True draft-model speculative decoding (separate small draft model).
    llama_model * draft_model = nullptr;
    llama_context * draft_ctx = nullptr;
    int32_t draft_max = 0;
    std::vector<llama_token> draft_last_tokens;
};

extern "C" void oxide_engine_set_prompt_lookup(OxideEngine * eng, int32_t max_drafts) {
    if (!eng) return;
    eng->prompt_lookup_drafts = max_drafts > 0 ? std::min<int32_t>(max_drafts, 8) : 0;
}

/// Zero-VRAM n-gram prompt-lookup drafter: searches `history[0..len-1]` backwards
/// for the longest matching suffix n-gram (n = 4 down to 2) and copies up to
/// `max_draft` continuation tokens into `out_drafts`. Returns number of drafts.
extern "C" int32_t oxide_prompt_lookup_draft(const int32_t * history,
                                             int32_t len,
                                             int32_t max_draft,
                                             int32_t * out_drafts) {
    if (!history || !out_drafts || len < 3 || max_draft <= 0) {
        return 0;
    }
    const int32_t max_n = std::min<int32_t>(4, len - 1);
    for (int32_t n = max_n; n >= 2; --n) {
        const int32_t suffix_start = len - n;
        for (int32_t i = suffix_start - 1; i >= 0; --i) {
            bool match = true;
            for (int32_t k = 0; k < n; ++k) {
                if (history[i + k] != history[suffix_start + k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const int32_t avail = suffix_start - (i + n);
                const int32_t take = std::min<int32_t>(max_draft, avail);
                if (take > 0) {
                    for (int32_t d = 0; d < take; ++d) {
                        out_drafts[d] = history[i + n + d];
                    }
                    return take;
                }
            }
        }
    }
    return 0;
}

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

static enum ggml_type oxide_parse_kv_type(const char * s) {
    if (!s || s[0] == '\0' || std::strcmp(s, "f16") == 0) return GGML_TYPE_F16;
    if (std::strcmp(s, "q8_0") == 0) return GGML_TYPE_Q8_0;
    if (std::strcmp(s, "q4_0") == 0) return GGML_TYPE_Q4_0;
    if (std::strcmp(s, "q4_1") == 0) return GGML_TYPE_Q4_1;
    if (std::strcmp(s, "q5_0") == 0) return GGML_TYPE_Q5_0;
    if (std::strcmp(s, "q5_1") == 0) return GGML_TYPE_Q5_1;
    if (std::strcmp(s, "iq4_nl") == 0) return GGML_TYPE_IQ4_NL;
    return GGML_TYPE_F16;
}

extern "C" OxideEngine * oxide_engine_create(const char * model_path,
                                             const char * cpu_moe_regex,
                                             int32_t n_gpu_layers,
                                             int32_t n_ctx,
                                             int32_t n_threads,
                                             bool use_mmap,
                                             bool defer_experts,
                                             int32_t external_moe_first_layer,
                                             int32_t mtp_drafts,
                                             OxideMoeCallbacks cbs,
                                             const char * lora_path,
                                             const char * kv_type) {
    if (!model_path || model_path[0] == '\0') {
        return nullptr;
    }

    try {
#if !defined(_WIN32)
        // With external MoE streaming, keep large CPU-side weights (e.g. token_embd)
        // safely mmapped/unpinned while preserving small (~2 MiB) CUDA_Host pinned
        // staging buffers for fast async D2H/H2D graph split transfers.
        if (external_moe_first_layer >= 0 &&
            std::getenv("GGML_CUDA_NO_PINNED") == nullptr &&
            std::getenv("GGML_CUDA_NO_PINNED_WEIGHTS") == nullptr) {
            setenv("GGML_CUDA_NO_PINNED_WEIGHTS", "1", 0);
        }
#endif
        llama_backend_init();

        OxideEngine * eng = new OxideEngine();
        eng->cbs = cbs;
        eng->external_moe_first_layer = external_moe_first_layer;
        eng->mtp_drafts = mtp_drafts > 0 ? mtp_drafts : 0;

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
        if (external_moe_first_layer >= 0) {
            mparams.use_mmap = true;
            mparams.defer_ple = true;
        }
        mparams.mtp = eng->mtp_drafts > 0;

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
        cparams.n_ubatch = 64;
        cparams.n_threads = static_cast<uint32_t>(n_threads);
        cparams.n_threads_batch = static_cast<uint32_t>(n_threads);
        cparams.flash_attn = true;
        const enum ggml_type kv_t = oxide_parse_kv_type(kv_type);
        cparams.type_k = kv_t;
        cparams.type_v = kv_t;
        if (kv_t != GGML_TYPE_F16) {
            cparams.idx_type_k = GGML_TYPE_Q8_0;
        }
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
        cparams.external_moe_cuda_fn = cbs.on_external_moe_cuda;
        cparams.external_moe_user_data = cbs.user_data;
        const bool enable_mtp = eng->mtp_drafts > 0 && llama_model_n_nextn_layer(eng->model) > 0;
        cparams.mtp = enable_mtp;
        cparams.mtp_op_type = MTP_OP_NONE;

        eng->ctx = llama_init_from_model(eng->model, cparams);
        if (!eng->ctx) {
            llama_free_model(eng->model);
            delete eng;
            return nullptr;
        }

        if (enable_mtp) {
            llama_context_params cparams_mtp = cparams;
            cparams_mtp.mtp = true;
            cparams_mtp.mtp_op_type = MTP_OP_WARMUP;
            eng->ctx_mtp = llama_init_from_model(eng->model, cparams_mtp);
            if (!eng->ctx_mtp) {
                llama_free(eng->ctx);
                llama_free_model(eng->model);
                delete eng;
                return nullptr;
            }
            llama_set_mtp_target_context(eng->ctx_mtp, eng->ctx);
            llama_set_mtp_op_type(eng->ctx_mtp, MTP_OP_NONE);
        }

        if (lora_path && lora_path[0] != '\0') {
            eng->lora_adapter = llama_lora_adapter_init(eng->model, lora_path);
            if (!eng->lora_adapter) {
                if (eng->ctx_mtp) llama_free(eng->ctx_mtp);
                llama_free(eng->ctx);
                llama_free_model(eng->model);
                delete eng;
                return nullptr;
            }
            if (llama_lora_adapter_set(eng->ctx, eng->lora_adapter, 1.0f) != 0 ||
                (eng->ctx_mtp && llama_lora_adapter_set(eng->ctx_mtp, eng->lora_adapter, 1.0f) != 0)) {
                llama_lora_adapter_free(eng->lora_adapter);
                if (eng->ctx_mtp) llama_free(eng->ctx_mtp);
                llama_free(eng->ctx);
                llama_free_model(eng->model);
                delete eng;
                return nullptr;
            }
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
    if (eng->lora_adapter) {
        if (eng->ctx_mtp) llama_lora_adapter_remove(eng->ctx_mtp, eng->lora_adapter);
        if (eng->ctx) llama_lora_adapter_remove(eng->ctx, eng->lora_adapter);
        llama_lora_adapter_free(eng->lora_adapter);
        eng->lora_adapter = nullptr;
    }
    if (eng->ctx_mtp) {
        llama_free(eng->ctx_mtp);
        eng->ctx_mtp = nullptr;
    }
    if (eng->draft_ctx) {
        llama_free(eng->draft_ctx);
        eng->draft_ctx = nullptr;
    }
    if (eng->draft_model) {
        llama_free_model(eng->draft_model);
        eng->draft_model = nullptr;
    }
    if (eng->ctx) {
        llama_free(eng->ctx);
    }
    if (eng->model) {
        llama_free_model(eng->model);
    }
    delete eng;
}

static llama_token oxide_argmax_with_margin(const float * logits, int32_t n_vocab, float * out_margin) {
    if (!logits || n_vocab <= 0) {
        if (out_margin) *out_margin = 0.0f;
        return 0;
    }
    int32_t best = 0;
    float best_val = logits[0];
    float second_val = -1e30f;
    for (int32_t i = 1; i < n_vocab; ++i) {
        const float v = logits[i];
        if (v > best_val) {
            second_val = best_val;
            best_val = v;
            best = i;
        } else if (v > second_val) {
            second_val = v;
        }
    }
    if (out_margin) {
        *out_margin = best_val - second_val;
    }
    return best;
}

static llama_token oxide_argmax(const float * logits, int32_t n_vocab) {
    return oxide_argmax_with_margin(logits, n_vocab, nullptr);
}

static enum ggml_type oxide_kv_type_from_i32(int32_t kv_type) {
    switch (kv_type) {
        case 1:  return GGML_TYPE_Q4_0;
        case 2:  return GGML_TYPE_Q8_0;
        case 3:  return GGML_TYPE_Q4_1;
        case 4:  return GGML_TYPE_Q5_0;
        case 5:  return GGML_TYPE_Q5_1;
        case 6:  return GGML_TYPE_IQ4_NL;
        case 0:
        default: return GGML_TYPE_F16;
    }
}

static bool oxide_draft_sync_prompt(OxideEngine * eng, const std::vector<llama_token> & tokens, int32_t max_batch) {
    if (!eng || !eng->draft_ctx) {
        return false;
    }
    if (max_batch <= 0) {
        max_batch = 128;
    }

    const size_t n = tokens.size();
    size_t lcp = 0;
    const size_t prev = eng->draft_last_tokens.size();
    const size_t lim = std::min(prev, n);
    while (lcp < lim && eng->draft_last_tokens[lcp] == tokens[lcp]) {
        ++lcp;
    }

    if (lcp == n && lcp == prev && lcp > 0) {
        return true;
    }

    size_t start = 0;
    if (lcp == prev && lcp > 0 && lcp < n) {
        // Pure-append prefix reuse.
        start = lcp;
    } else {
        llama_kv_cache_clear(eng->draft_ctx);
        start = 0;
    }

    if (start >= n) {
        eng->draft_last_tokens = tokens;
        return true;
    }

    llama_batch batch = llama_batch_init(max_batch, 0, 1);
    size_t pos = start;
    while (pos < n) {
        const int32_t chunk = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(max_batch), n - pos));
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i] = tokens[pos + static_cast<size_t>(i)];
            batch.pos[i] = static_cast<int32_t>(pos + static_cast<size_t>(i));
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 0;
        }
        if (llama_decode(eng->draft_ctx, batch) != 0) {
            llama_batch_free(batch);
            return false;
        }
        pos += static_cast<size_t>(chunk);
    }
    llama_batch_free(batch);
    eng->draft_last_tokens = tokens;
    return true;
}

static int32_t oxide_draft_generate(
        OxideEngine * eng,
        llama_token cur,
        int32_t n_past,
        int32_t max_d,
        const llama_vocab * target_vocab,
        int32_t n_vocab,
        std::vector<int32_t> & out_drafts,
        llama_batch & dbatch,
        int32_t * out_decoded_len) {
    out_drafts.clear();
    int32_t decoded_len = 0;
    if (out_decoded_len) {
        *out_decoded_len = 0;
    }
    if (!eng || !eng->draft_ctx || max_d <= 0) {
        return 0;
    }

    for (int32_t j = 0; j < max_d; ++j) {
        const llama_token tok_in = (j == 0) ? cur : static_cast<llama_token>(out_drafts[static_cast<size_t>(j - 1)]);
        const int32_t pos = n_past + j;

        dbatch.n_tokens = 1;
        dbatch.token[0] = tok_in;
        dbatch.pos[0] = pos;
        dbatch.n_seq_id[0] = 1;
        dbatch.seq_id[0][0] = 0;
        dbatch.logits[0] = 1;

        if (llama_decode(eng->draft_ctx, dbatch) != 0) {
            break;
        }
        decoded_len = j + 1;

        const float * dlogits = llama_get_logits_ith(eng->draft_ctx, -1);
        if (!dlogits) {
            break;
        }

        float margin = 0.0f;
        const llama_token d = oxide_argmax_with_margin(dlogits, n_vocab, &margin);

        if (j >= 1 && margin < 0.25f) {
            // Stop before adding this low-confidence tail draft.
            // Keep decoded_len accurate so oxide_draft_restore_and_sync can
            // reuse the already-decoded state when n_acc == k_draft.
            break;
        }

        if (d < 0 || d >= n_vocab || llama_vocab_is_eog(target_vocab, d)) {
            break;
        }

        out_drafts.push_back(static_cast<int32_t>(d));
    }

    if (out_decoded_len) {
        *out_decoded_len = decoded_len;
    }
    return static_cast<int32_t>(out_drafts.size());
}

static bool oxide_draft_restore_and_sync(
        OxideEngine * eng,
        int dckpt_mode,
        llama_ckpt_data & dckpt_data,
        bool dckpt_ok,
        int32_t n_past,
        llama_token cur,
        const std::vector<int32_t> & drafts,
        int32_t n_acc,
        int32_t draft_decoded_len,
        llama_batch & dbatch) {
    // We need draft_ctx to hold [cur, drafts[0..n_acc-1]] at [n_past..n_past+n_acc],
    // i.e. want_len = 1 + n_acc tokens beyond n_past.
    // Because oxide_draft_generate decoded a prefix of [cur, drafts[0..k_draft-1]]
    // of length `draft_decoded_len`, we can skip checkpoint restore + replay
    // whenever draft_decoded_len <= want_len (zero-replay fast path!).
    const int32_t want_len = 1 + n_acc;
    if (draft_decoded_len > 0 && draft_decoded_len <= want_len) {
        if (dckpt_ok && dckpt_mode != LLAMA_SPEC_CKPT_NONE) {
            llama_spec_ckpt_discard(eng->draft_ctx, dckpt_data);
        }
        const int32_t n_append = want_len - draft_decoded_len;
        if (n_append == 0) {
            return true;
        }
        dbatch.n_tokens = n_append;
        for (int32_t i = 0; i < n_append; ++i) {
            const int32_t idx = draft_decoded_len + i; // 1..n_acc
            dbatch.token[i] = static_cast<llama_token>(drafts[static_cast<size_t>(idx - 1)]);
            dbatch.pos[i] = n_past + idx;
            dbatch.n_seq_id[i] = 1;
            dbatch.seq_id[i][0] = 0;
            dbatch.logits[i] = 0;
        }
        return llama_decode(eng->draft_ctx, dbatch) == 0;
    }

    if (dckpt_ok && dckpt_mode != LLAMA_SPEC_CKPT_NONE) {
        llama_spec_ckpt_restore_ex(
            eng->draft_ctx, dckpt_data, 0, static_cast<llama_pos>(n_past), 0);
    } else {
        llama_kv_cache_seq_rm(eng->draft_ctx, 0, n_past, -1);
    }
    dbatch.n_tokens = want_len;
    dbatch.token[0] = cur;
    dbatch.pos[0] = n_past;
    dbatch.n_seq_id[0] = 1;
    dbatch.seq_id[0][0] = 0;
    dbatch.logits[0] = 0;
    for (int32_t j = 0; j < n_acc; ++j) {
        dbatch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
        dbatch.pos[j + 1] = n_past + 1 + j;
        dbatch.n_seq_id[j + 1] = 1;
        dbatch.seq_id[j + 1][0] = 0;
        dbatch.logits[j + 1] = 0;
    }
    return llama_decode(eng->draft_ctx, dbatch) == 0;
}

extern "C" int32_t oxide_engine_load_draft_model(
        OxideEngine * eng,
        const char * draft_path,
        int32_t draft_max,
        int32_t n_ctx,
        int32_t n_threads,
        int32_t n_gpu_layers,
        int32_t kv_type) {
    if (!eng || !eng->model || !draft_path || draft_path[0] == '\0') {
        return -1;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.use_mmap = true;
    mparams.use_mlock = false;

    llama_model * dmodel = llama_model_load_from_file(draft_path, mparams);
    if (!dmodel) {
        return -1;
    }

    const int32_t target_n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(eng->model));
    const int32_t draft_n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(dmodel));
    if (draft_n_vocab != target_n_vocab) {
        llama_free_model(dmodel);
        return -2;
    }

    llama_context_params cparams = llama_context_default_params();
    const uint32_t d_train_ctx = static_cast<uint32_t>(std::max<int32_t>(512, llama_n_ctx_train(dmodel)));
    cparams.n_ctx = std::min<uint32_t>(static_cast<uint32_t>(std::max<int32_t>(512, n_ctx)), d_train_ctx);
    cparams.n_batch = 128;
    cparams.n_ubatch = 64;
    cparams.n_threads = static_cast<uint32_t>(std::max<int32_t>(1, n_threads));
    cparams.n_threads_batch = static_cast<uint32_t>(std::max<int32_t>(1, n_threads));
    cparams.flash_attn = true;
    const enum ggml_type kv_t = oxide_kv_type_from_i32(kv_type);
    cparams.type_k = kv_t;
    cparams.type_v = kv_t;
    if (kv_t != GGML_TYPE_F16) {
        cparams.idx_type_k = GGML_TYPE_Q8_0;
    }

    llama_context * dctx = llama_init_from_model(dmodel, cparams);
    if (!dctx) {
        llama_free_model(dmodel);
        return -3;
    }

    if (eng->draft_ctx) {
        llama_free(eng->draft_ctx);
        eng->draft_ctx = nullptr;
    }
    if (eng->draft_model) {
        llama_free_model(eng->draft_model);
        eng->draft_model = nullptr;
    }

    eng->draft_model = dmodel;
    eng->draft_ctx = dctx;
    eng->draft_max = std::clamp<int32_t>(draft_max, 1, 12);
    eng->draft_last_tokens.clear();
    return 0;
}

extern "C" int32_t oxide_engine_cached_tokens(const OxideEngine * eng) {
    if (!eng) {
        return 0;
    }
    return static_cast<int32_t>(eng->last_tokens.size());
}

extern "C" int64_t oxide_engine_save_session(OxideEngine * eng, const char * path) {
    if (!eng || !eng->ctx || !path || path[0] == '\0') {
        return -1;
    }
    if (eng->last_tokens.empty()) {
        return 0;
    }
    try {
        const size_t written = llama_state_seq_save_file(
            eng->ctx,
            path,
            0,
            eng->last_tokens.data(),
            eng->last_tokens.size());
        return written > 0 ? static_cast<int64_t>(written) : -2;
    } catch (...) {
        return -3;
    }
}

extern "C" int64_t oxide_engine_load_session(
        OxideEngine * eng,
        const char * path,
        int32_t * out_tokens) {
    if (out_tokens) {
        *out_tokens = 0;
    }
    if (!eng || !eng->ctx || !path || path[0] == '\0') {
        return -1;
    }
    try {
        llama_kv_cache_clear(eng->ctx);
        eng->last_tokens.clear();
        if (eng->ctx_mtp) {
            llama_kv_cache_clear(eng->ctx_mtp);
        }
        if (eng->draft_ctx) {
            llama_kv_cache_clear(eng->draft_ctx);
            eng->draft_last_tokens.clear();
        }
        const size_t cap = static_cast<size_t>(std::max<uint32_t>(1, llama_n_ctx(eng->ctx)));
        std::vector<llama_token> buf(cap);
        size_t n_tok = 0;
        const size_t read_bytes = llama_state_seq_load_file(
            eng->ctx,
            path,
            0,
            buf.data(),
            buf.size(),
            &n_tok);
        if (read_bytes == 0 || n_tok > buf.size()) {
            llama_kv_cache_clear(eng->ctx);
            eng->last_tokens.clear();
            return -2;
        }
        buf.resize(n_tok);
        eng->last_tokens = std::move(buf);
        if (out_tokens) {
            *out_tokens = static_cast<int32_t>(n_tok);
        }
        return static_cast<int64_t>(read_bytes);
    } catch (...) {
        llama_kv_cache_clear(eng->ctx);
        eng->last_tokens.clear();
        return -3;
    }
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
        stats->mtp_drafted = 0;
        stats->mtp_accepted = 0;
        stats->mtp_rounds = 0;
        stats->mtp_ms = 0.0;
        stats->verify_ms = 0.0;
        stats->n_cached = 0;
    }

    try {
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

        const bool use_mtp = eng->mtp_drafts > 0 && eng->ctx_mtp != nullptr;
        int32_t n_common = 0;
        if (!use_mtp && !eng->last_tokens.empty()) {
            const int32_t prev_len = static_cast<int32_t>(eng->last_tokens.size());
            const int32_t max_common = std::min<int32_t>(n_prompt - 1, prev_len);
            while (n_common < max_common &&
                   tokens[static_cast<size_t>(n_common)] == eng->last_tokens[static_cast<size_t>(n_common)]) {
                ++n_common;
            }
            if (n_common > 0 && n_common == prev_len) {
                // Pure append on top of loaded/cached session state.
            } else if (n_common > 0 && llama_kv_cache_seq_rm(eng->ctx, 0, n_common, -1)) {
                // Partial prefix trim succeeded (standard attention model).
            } else {
                n_common = 0;
                llama_kv_cache_clear(eng->ctx);
            }
        } else {
            llama_kv_cache_clear(eng->ctx);
        }
        if (eng->ctx_mtp) {
            llama_kv_cache_clear(eng->ctx_mtp);
        }
        eng->last_tokens.clear();

        const int32_t n_embd = llama_model_n_embd(eng->model);
        const int32_t max_batch = std::max<int32_t>(1, std::min<int32_t>(128, n_ctx));
        llama_batch batch = llama_batch_init(max_batch, 0, 1);

        std::vector<float> prev_chunk_hidden(use_mtp ? static_cast<size_t>(n_embd) : 0, 0.0f);
        std::vector<float> cond_hidden;

        auto pp_start = std::chrono::steady_clock::now();
        int32_t pos = n_common;
        const int32_t n_prompt_eval = n_prompt - n_common;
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
            if (use_mtp) {
                const float * all_embd = llama_get_embeddings(eng->ctx);
                cond_hidden.resize(static_cast<size_t>(chunk) * static_cast<size_t>(n_embd));
                std::memcpy(cond_hidden.data(), prev_chunk_hidden.data(),
                            static_cast<size_t>(n_embd) * sizeof(float));
                if (all_embd) {
                    for (int32_t i = 1; i < chunk; ++i) {
                        std::memcpy(cond_hidden.data() + static_cast<size_t>(i) * n_embd,
                                    all_embd + static_cast<size_t>(i - 1) * n_embd,
                                    static_cast<size_t>(n_embd) * sizeof(float));
                    }
                    std::memcpy(prev_chunk_hidden.data(),
                                all_embd + static_cast<size_t>(chunk - 1) * n_embd,
                                static_cast<size_t>(n_embd) * sizeof(float));
                } else {
                    std::memset(cond_hidden.data() + static_cast<size_t>(n_embd), 0,
                                static_cast<size_t>(chunk - 1) * static_cast<size_t>(n_embd) * sizeof(float));
                }
                for (int32_t i = 0; i < chunk; ++i) {
                    batch.logits[i] = 0;
                }
                llama_set_draft_input_hidden_state_copy(eng->ctx_mtp, cond_hidden.data(), cond_hidden.size());
                llama_set_mtp_op_type(eng->ctx_mtp, MTP_OP_WARMUP);
                const int32_t wrc = llama_decode(eng->ctx_mtp, batch);
                llama_set_mtp_op_type(eng->ctx_mtp, MTP_OP_NONE);
                if (wrc != 0) {
                    llama_batch_free(batch);
                    return -3;
                }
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
        int32_t mtp_drafted = 0;
        int32_t mtp_accepted = 0;
        int32_t mtp_rounds = 0;
        double mtp_ms = 0.0;
        double verify_ms = 0.0;

        auto emit_token = [&](llama_token tok) -> bool {
            if (llama_vocab_is_eog(vocab, tok)) {
                return false;
            }
            int32_t plen = llama_token_to_piece(eng->model, tok, piece.data(),
                                                static_cast<int32_t>(piece.size()), 0, true);
            if (plen < 0) {
                piece.resize(static_cast<size_t>(-plen));
                plen = llama_token_to_piece(eng->model, tok, piece.data(),
                                            static_cast<int32_t>(piece.size()), 0, true);
            }
            if (plen > 0 && on_piece) {
                on_piece(ud, piece.data(), plen);
            }
            ++n_gen;
            return true;
        };

        auto tg_start = std::chrono::steady_clock::now();
        const bool use_draft_model = !use_mtp && eng->draft_ctx != nullptr && eng->draft_max > 0;
        if (use_draft_model) {
            // True draft-model speculative decoding (greedy, lossless).
            if (max_tokens > 0 && emit_token(cur)) {
                int32_t n_past = n_prompt;
                std::vector<llama_token> decoded_tokens = tokens;
                const size_t safe_reserve = std::min<size_t>(
                static_cast<size_t>(n_prompt) + static_cast<size_t>(std::max<int32_t>(0, max_tokens)),
                static_cast<size_t>(llama_n_ctx(eng->ctx)));
            decoded_tokens.reserve(safe_reserve);

                if (!oxide_draft_sync_prompt(eng, tokens, max_batch)) {
                    llama_batch_free(batch);
                    return -6;
                }

                llama_ckpt_data ckpt_data{ LLAMA_CHECKPOINT_SPEC, 0, 0 };
                int ckpt_mode = llama_spec_ckpt_init(
                    eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_PER_STEP, eng->draft_max + 1);
                if (ckpt_mode == LLAMA_SPEC_CKPT_NONE) {
                    ckpt_mode = llama_spec_ckpt_init(
                        eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_AUTO, eng->draft_max + 1);
                }

                llama_ckpt_data dckpt_data{ LLAMA_CHECKPOINT_SPEC, 0, 0 };
                int dckpt_mode = llama_spec_ckpt_init(
                    eng->draft_ctx, dckpt_data, LLAMA_SPEC_CKPT_GPU_FALLBACK, eng->draft_max + 1);
                if (dckpt_mode == LLAMA_SPEC_CKPT_NONE) {
                    dckpt_mode = llama_spec_ckpt_init(
                        eng->draft_ctx, dckpt_data, LLAMA_SPEC_CKPT_AUTO, eng->draft_max + 1);
                }

                llama_batch dbatch = llama_batch_init(eng->draft_max + 2, 0, 1);
                std::vector<int32_t> drafts;
                drafts.reserve(static_cast<size_t>(eng->draft_max));
                std::vector<llama_token> ids;
                ids.reserve(static_cast<size_t>(eng->draft_max) + 1);

                bool done = false;
                bool draft_disabled = false;
                size_t draft_synced_len = 0;
                int32_t recent_rounds = 0;
                int32_t recent_drafted = 0;
                int32_t recent_accepted = 0;
                while (!done && n_gen < max_tokens && n_past + 1 < n_ctx) {
                    const int32_t remaining = max_tokens - n_gen;
                    const int32_t max_d = std::min<int32_t>(
                        eng->draft_max,
                        std::min<int32_t>(remaining - 1, n_ctx - n_past - 2));

                    if (draft_disabled || max_d <= 0) {
                        batch.n_tokens = 1;
                        batch.token[0] = cur;
                        batch.pos[0] = n_past;
                        batch.n_seq_id[0] = 1;
                        batch.seq_id[0][0] = 0;
                        batch.logits[0] = 1;
                        if (llama_decode(eng->ctx, batch) != 0) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -6;
                        }
                        if (!draft_disabled) {
                            // Keep draft_ctx in sync (no draft room, but advance by 1).
                            dbatch.n_tokens = 1;
                            dbatch.token[0] = cur;
                            dbatch.pos[0] = n_past;
                            dbatch.n_seq_id[0] = 1;
                            dbatch.seq_id[0][0] = 0;
                            dbatch.logits[0] = 0;
                            if (llama_decode(eng->draft_ctx, dbatch) != 0) {
                                llama_batch_free(dbatch);
                                llama_batch_free(batch);
                                return -6;
                            }
                        }
                        decoded_tokens.push_back(cur);
                        ++n_past;
                        const float * l = llama_get_logits_ith(eng->ctx, -1);
                        if (!l) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -5;
                        }
                        cur = oxide_argmax(l, n_vocab);
                        if (!emit_token(cur)) {
                            break;
                        }
                        continue;
                    }

                    auto mtp_t0 = std::chrono::steady_clock::now();
                    const bool dckpt_ok = (dckpt_mode != LLAMA_SPEC_CKPT_NONE) &&
                                          llama_spec_ckpt_save(eng->draft_ctx, dckpt_data, 0);
                    int32_t draft_decoded_len = 0;
                    const int32_t k_draft = oxide_draft_generate(
                        eng, cur, n_past, max_d, vocab, n_vocab, drafts, dbatch, &draft_decoded_len);
                    auto mtp_t1 = std::chrono::steady_clock::now();
                    mtp_ms += std::chrono::duration<double, std::milli>(mtp_t1 - mtp_t0).count();

                    if (k_draft <= 0) {
                        if (!oxide_draft_restore_and_sync(
                                eng, dckpt_mode, dckpt_data, dckpt_ok, n_past, cur, drafts, 0, draft_decoded_len, dbatch)) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -6;
                        }
                        batch.n_tokens = 1;
                        batch.token[0] = cur;
                        batch.pos[0] = n_past;
                        batch.n_seq_id[0] = 1;
                        batch.seq_id[0][0] = 0;
                        batch.logits[0] = 1;
                        if (llama_decode(eng->ctx, batch) != 0) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -6;
                        }
                        decoded_tokens.push_back(cur);
                        ++n_past;
                        const float * l = llama_get_logits_ith(eng->ctx, -1);
                        if (!l) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -5;
                        }
                        cur = oxide_argmax(l, n_vocab);
                        if (!emit_token(cur)) {
                            break;
                        }
                        continue;
                    }

                    auto ver_t0 = std::chrono::steady_clock::now();
                    const int32_t n_verify = 1 + k_draft;
                    if (ckpt_mode != LLAMA_SPEC_CKPT_NONE) {
                        llama_spec_ckpt_init(eng->ctx, ckpt_data, ckpt_mode, n_verify);
                    }
                    const bool ckpt_ok = (ckpt_mode != LLAMA_SPEC_CKPT_NONE) &&
                                         llama_spec_ckpt_save(eng->ctx, ckpt_data, 0);

                    batch.n_tokens = n_verify;
                    batch.token[0] = cur;
                    batch.pos[0] = n_past;
                    batch.n_seq_id[0] = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0] = 1;
                    for (int32_t j = 0; j < k_draft; ++j) {
                        batch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                        batch.pos[j + 1] = n_past + 1 + j;
                        batch.n_seq_id[j + 1] = 1;
                        batch.seq_id[j + 1][0] = 0;
                        batch.logits[j + 1] = 1;
                    }
                    if (llama_decode(eng->ctx, batch) != 0) {
                        llama_batch_free(dbatch);
                        llama_batch_free(batch);
                        return -6;
                    }

                    ids.clear();
                    int32_t n_acc = 0;
                    for (int32_t j = 0; j <= k_draft; ++j) {
                        const float * vl = llama_get_logits_ith(eng->ctx, j);
                        if (!vl) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -5;
                        }
                        const llama_token tgt = oxide_argmax(vl, n_vocab);
                        ids.push_back(tgt);
                        if (j < k_draft && tgt == static_cast<llama_token>(drafts[static_cast<size_t>(j)])) {
                            ++n_acc;
                        } else {
                            break;
                        }
                    }

                    if (n_acc < k_draft) {
                        if (ckpt_ok) {
                            // Keep batch indices [0..n_acc] = [cur, d0..d_{n_acc-1}]
                            // at positions [n_past..n_past+n_acc].
                            const auto res = llama_spec_ckpt_restore_ex(
                                eng->ctx, ckpt_data, 0, n_past, n_acc);
                            if (res == LLAMA_SPEC_CKPT_RESTORE_FAILED) {
                                llama_batch_free(dbatch);
                                llama_batch_free(batch);
                                return -6;
                            }
                            if (res == LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED) {
                                batch.n_tokens = 1 + n_acc;
                                batch.token[0] = cur;
                                batch.pos[0] = n_past;
                                batch.n_seq_id[0] = 1;
                                batch.seq_id[0][0] = 0;
                                batch.logits[0] = 0;
                                for (int32_t j = 0; j < n_acc; ++j) {
                                    batch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                                    batch.pos[j + 1] = n_past + 1 + j;
                                    batch.n_seq_id[j + 1] = 1;
                                    batch.seq_id[j + 1][0] = 0;
                                    batch.logits[j + 1] = 0;
                                }
                                if (llama_decode(eng->ctx, batch) != 0) {
                                    llama_batch_free(dbatch);
                                    llama_batch_free(batch);
                                    return -6;
                                }
                            }
                        } else {
                            llama_kv_cache_seq_rm(eng->ctx, 0, n_past + 1 + n_acc, -1);
                        }
                    } else if (ckpt_ok) {
                        llama_spec_ckpt_discard(eng->ctx, ckpt_data);
                    }
                    if (!oxide_draft_restore_and_sync(
                            eng, dckpt_mode, dckpt_data, dckpt_ok, n_past, cur, drafts, n_acc, draft_decoded_len, dbatch)) {
                        llama_batch_free(dbatch);
                        llama_batch_free(batch);
                        return -6;
                    }
                    auto ver_t1 = std::chrono::steady_clock::now();
                    verify_ms += std::chrono::duration<double, std::milli>(ver_t1 - ver_t0).count();

                    mtp_drafted += k_draft;
                    mtp_accepted += n_acc;
                    ++mtp_rounds;

                    decoded_tokens.push_back(cur);
                    for (int32_t j = 0; j < n_acc; ++j) {
                        decoded_tokens.push_back(static_cast<llama_token>(drafts[static_cast<size_t>(j)]));
                    }
                    n_past += 1 + n_acc;

                    recent_rounds += 1;
                    recent_drafted += k_draft;
                    recent_accepted += n_acc;
                    if (recent_rounds >= 8) {
                        if (recent_drafted > 0 && recent_accepted * 100 < recent_drafted * 30) {
                            draft_disabled = true;
                            draft_synced_len = decoded_tokens.size();
                        }
                        recent_rounds = 0;
                        recent_drafted = 0;
                        recent_accepted = 0;
                    }

                    for (size_t j = 0; j < ids.size(); ++j) {
                        if (n_gen >= max_tokens) {
                            done = true;
                            break;
                        }
                        if (!emit_token(ids[j])) {
                            done = true;
                            break;
                        }
                        cur = ids[j];
                    }
                }

                if (draft_disabled) {
                    eng->draft_last_tokens.assign(
                        decoded_tokens.begin(),
                        decoded_tokens.begin() + static_cast<ptrdiff_t>(draft_synced_len));
                } else {
                    eng->draft_last_tokens = decoded_tokens;
                }
                eng->last_tokens = std::move(decoded_tokens);
                llama_batch_free(dbatch);
            }
        } else if (!use_mtp && eng->prompt_lookup_drafts <= 0) {
            std::vector<llama_token> decoded_tokens = tokens;
            const size_t safe_reserve = std::min<size_t>(
                static_cast<size_t>(n_prompt) + static_cast<size_t>(std::max<int32_t>(0, max_tokens)),
                static_cast<size_t>(llama_n_ctx(eng->ctx)));
            decoded_tokens.reserve(safe_reserve);
            for (int32_t i = 0; i < max_tokens; ++i) {
                if (!emit_token(cur)) {
                    break;
                }
                if (i + 1 >= max_tokens || n_prompt + n_gen > n_ctx) {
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
                decoded_tokens.push_back(cur);
                logits = llama_get_logits_ith(eng->ctx, -1);
                if (!logits) {
                    llama_batch_free(batch);
                    return -5;
                }
                cur = oxide_argmax(logits, n_vocab);
            }
            eng->last_tokens = std::move(decoded_tokens);
        } else if (!use_mtp && eng->prompt_lookup_drafts > 0) {
            // Lossless Prompt-Lookup (n-gram) Speculative Decoding (0 MB extra VRAM).
            if (max_tokens > 0 && emit_token(cur)) {
                int32_t n_past = n_prompt;
                std::vector<int32_t> history;
                history.reserve(static_cast<size_t>(n_prompt + max_tokens));
                for (int32_t pi = 0; pi < n_prompt; ++pi) {
                    history.push_back(static_cast<int32_t>(tokens[static_cast<size_t>(pi)]));
                }
                history.push_back(static_cast<int32_t>(cur));

                llama_ckpt_data ckpt_data{ LLAMA_CHECKPOINT_SPEC, 0, 0 };
                int ckpt_mode = llama_spec_ckpt_init(
                    eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_PER_STEP, eng->prompt_lookup_drafts + 1);
                if (ckpt_mode == LLAMA_SPEC_CKPT_NONE) {
                    ckpt_mode = llama_spec_ckpt_init(
                        eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_AUTO, eng->prompt_lookup_drafts + 1);
                }

                std::vector<int32_t> drafts(static_cast<size_t>(eng->prompt_lookup_drafts));
                std::vector<llama_token> ids;
                ids.reserve(static_cast<size_t>(eng->prompt_lookup_drafts) + 1);

                bool done = false;
                while (!done && n_gen < max_tokens && n_past + 1 < n_ctx) {
                    const int32_t remaining = max_tokens - n_gen;
                    const int32_t max_d = std::min<int32_t>(
                        eng->prompt_lookup_drafts,
                        std::min<int32_t>(remaining - 1, n_ctx - n_past - 2));
                    const int32_t k_draft = (max_d > 0)
                        ? oxide_prompt_lookup_draft(
                              history.data(),
                              static_cast<int32_t>(history.size()),
                              max_d,
                              drafts.data())
                        : 0;

                    if (k_draft <= 0) {
                        batch.n_tokens = 1;
                        batch.token[0] = cur;
                        batch.pos[0] = n_past;
                        batch.n_seq_id[0] = 1;
                        batch.seq_id[0][0] = 0;
                        batch.logits[0] = 1;
                        if (llama_decode(eng->ctx, batch) != 0) {
                            llama_batch_free(batch);
                            return -6;
                        }
                        ++n_past;
                        logits = llama_get_logits_ith(eng->ctx, -1);
                        if (!logits) {
                            llama_batch_free(batch);
                            return -5;
                        }
                        cur = oxide_argmax(logits, n_vocab);
                        if (!emit_token(cur)) {
                            break;
                        }
                        history.push_back(static_cast<int32_t>(cur));
                        continue;
                    }

                    auto ver_t0 = std::chrono::steady_clock::now();
                    const int32_t n_verify = 1 + k_draft;
                    if (ckpt_mode != LLAMA_SPEC_CKPT_NONE) {
                        llama_spec_ckpt_init(eng->ctx, ckpt_data, ckpt_mode, n_verify);
                    }
                    const bool ckpt_ok = (ckpt_mode != LLAMA_SPEC_CKPT_NONE) &&
                                         llama_spec_ckpt_save(eng->ctx, ckpt_data, 0);

                    batch.n_tokens = n_verify;
                    batch.token[0] = cur;
                    batch.pos[0] = n_past;
                    batch.n_seq_id[0] = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0] = 1;
                    for (int32_t j = 0; j < k_draft; ++j) {
                        batch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                        batch.pos[j + 1] = n_past + 1 + j;
                        batch.n_seq_id[j + 1] = 1;
                        batch.seq_id[j + 1][0] = 0;
                        batch.logits[j + 1] = 1;
                    }
                    if (llama_decode(eng->ctx, batch) != 0) {
                        llama_batch_free(batch);
                        return -6;
                    }

                    ids.clear();
                    int32_t n_acc = 0;
                    for (int32_t j = 0; j <= k_draft; ++j) {
                        const float * vl = llama_get_logits_ith(eng->ctx, j);
                        if (!vl) {
                            llama_batch_free(batch);
                            return -5;
                        }
                        const llama_token tgt = oxide_argmax(vl, n_vocab);
                        ids.push_back(tgt);
                        if (j < k_draft && tgt == static_cast<llama_token>(drafts[static_cast<size_t>(j)])) {
                            ++n_acc;
                        } else {
                            break;
                        }
                    }

                    if (n_acc < k_draft) {
                        if (ckpt_ok) {
                            const auto res = llama_spec_ckpt_restore_ex(
                                eng->ctx, ckpt_data, 0, n_past, n_acc);
                            if (res == LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED) {
                                batch.n_tokens = 1 + n_acc;
                                batch.token[0] = cur;
                                batch.pos[0] = n_past;
                                batch.n_seq_id[0] = 1;
                                batch.seq_id[0][0] = 0;
                                batch.logits[0] = 0;
                                for (int32_t j = 0; j < n_acc; ++j) {
                                    batch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                                    batch.pos[j + 1] = n_past + 1 + j;
                                    batch.n_seq_id[j + 1] = 1;
                                    batch.seq_id[j + 1][0] = 0;
                                    batch.logits[j + 1] = 0;
                                }
                                if (llama_decode(eng->ctx, batch) != 0) {
                                    llama_batch_free(batch);
                                    return -6;
                                }
                            }
                        } else {
                            llama_kv_cache_seq_rm(eng->ctx, 0, n_past + 1 + n_acc, -1);
                        }
                    } else if (ckpt_ok) {
                        llama_spec_ckpt_discard(eng->ctx, ckpt_data);
                    }
                    auto ver_t1 = std::chrono::steady_clock::now();
                    verify_ms += std::chrono::duration<double, std::milli>(ver_t1 - ver_t0).count();

                    mtp_drafted += k_draft;
                    mtp_accepted += n_acc;
                    ++mtp_rounds;

                    const int32_t n_ids = static_cast<int32_t>(ids.size());
                    for (int32_t j = 0; j < n_ids; ++j) {
                        if (!emit_token(ids[static_cast<size_t>(j)])) {
                            done = true;
                            break;
                        }
                        history.push_back(static_cast<int32_t>(ids[static_cast<size_t>(j)]));
                        if (n_gen >= max_tokens) {
                            done = true;
                            break;
                        }
                    }
                    n_past += 1 + n_acc;
                    cur = ids.back();
                }
            }
        } else {
            // Native Qwen3.5/3.6 MTP Speculative Decoding with per-step GPU DeltaNet checkpointing.
            if (max_tokens > 0 && emit_token(cur)) {
                int32_t n_past = n_prompt;
                llama_ckpt_data ckpt_data{ LLAMA_CHECKPOINT_SPEC, 0, 0 };
                int ckpt_mode = llama_spec_ckpt_init(
                    eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_PER_STEP, eng->mtp_drafts + 1);
                if (ckpt_mode == LLAMA_SPEC_CKPT_NONE) {
                    ckpt_mode = llama_spec_ckpt_init(
                        eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_AUTO, eng->mtp_drafts + 1);
                }
                const char * margin_env = std::getenv("OXIDE_MTP_MARGIN");
                const float min_margin = margin_env ? std::strtof(margin_env, nullptr) : 0.0f;
                llama_token cached_first_draft = -1;
                float cached_first_margin = 1e9f;
                std::vector<float> cached_first_hidden(static_cast<size_t>(n_embd), 0.0f);
                std::vector<float> draft_hidden(static_cast<size_t>(n_embd), 0.0f);
                std::vector<float> acc_hidden;
                std::vector<llama_token> drafts;
                std::vector<llama_token> ids;
                drafts.reserve(static_cast<size_t>(eng->mtp_drafts));
                ids.reserve(static_cast<size_t>(eng->mtp_drafts) + 1);

                bool done = false;
                while (!done && n_gen < max_tokens && n_past + 1 < n_ctx) {
                    const int32_t remaining = max_tokens - n_gen;
                    const int32_t n_draft = std::min<int32_t>(
                        eng->mtp_drafts,
                        std::min<int32_t>(remaining - 1, n_ctx - n_past - 2));

                    if (n_draft <= 0) {
                        batch.n_tokens = 1;
                        batch.token[0] = cur;
                        batch.pos[0] = n_past;
                        batch.n_seq_id[0] = 1;
                        batch.seq_id[0][0] = 0;
                        batch.logits[0] = 1;
                        if (llama_decode(eng->ctx, batch) != 0) {
                            llama_batch_free(batch);
                            return -6;
                        }
                        const float * l = llama_get_logits_ith(eng->ctx, 0);
                        if (!l) {
                            llama_batch_free(batch);
                            return -5;
                        }
                        cur = oxide_argmax(l, n_vocab);
                        emit_token(cur);
                        break;
                    }

                    // 1. Draft n_draft tokens with MTP layer 40.
                    auto mtp_t0 = std::chrono::steady_clock::now();
                    drafts.clear();
                    llama_token draft_inp = cur;
                    int32_t draft_pos = n_past;
                    int32_t start_i = 0;
                    if (cached_first_draft >= 0) {
                        drafts.push_back(cached_first_draft);
                        draft_inp = cached_first_draft;
                        draft_hidden = cached_first_hidden;
                        draft_pos = n_past + 1;
                        start_i = (min_margin > 0.0f && cached_first_margin < min_margin) ? n_draft : 1;
                        cached_first_draft = -1;
                    } else {
                        draft_hidden = prev_chunk_hidden;
                    }

                    int32_t n_mtp_dec = 0;
                    if (start_i < n_draft) {
                        llama_set_mtp_op_type(eng->ctx_mtp, MTP_OP_DRAFT_GEN);
                        for (int32_t i = start_i; i < n_draft; ++i) {
                            llama_set_draft_input_hidden_state_copy(eng->ctx_mtp, draft_hidden.data(), draft_hidden.size());
                            batch.n_tokens = 1;
                            batch.token[0] = draft_inp;
                            batch.pos[0] = draft_pos;
                            batch.n_seq_id[0] = 1;
                            batch.seq_id[0][0] = 0;
                            batch.logits[0] = 1;
                            if (llama_decode(eng->ctx_mtp, batch) != 0) {
                                break;
                            }
                            ++n_mtp_dec;
                            const float * dl = llama_get_logits_ith(eng->ctx_mtp, 0);
                            if (!dl) {
                                break;
                            }
                            float margin = 0.0f;
                            llama_token d = oxide_argmax_with_margin(dl, n_vocab, &margin);
                            drafts.push_back(d);
                            if (min_margin > 0.0f && margin < min_margin) {
                                break;
                            }
                            const float * de = llama_get_embeddings_ith(eng->ctx_mtp, 0);
                            if (!de) {
                                break;
                            }
                            std::memcpy(draft_hidden.data(), de,
                                        static_cast<size_t>(n_embd) * sizeof(float));
                            draft_inp = d;
                            ++draft_pos;
                        }
                        llama_set_mtp_op_type(eng->ctx_mtp, MTP_OP_NONE);
                        if (n_mtp_dec > 0) {
                            llama_kv_cache_seq_rm(eng->ctx_mtp, 0, n_past + 1, -1);
                        }
                    }
                    auto mtp_t1 = std::chrono::steady_clock::now();
                    mtp_ms += std::chrono::duration<double, std::milli>(mtp_t1 - mtp_t0).count();

                    // 2. Checkpoint DeltaNet state & verify [cur, drafts[0..K-1]] in one batch.
                    auto ver_t0 = std::chrono::steady_clock::now();
                    const int32_t k_draft = static_cast<int32_t>(drafts.size());
                    const int32_t n_verify = 1 + k_draft;
                    if (ckpt_mode != LLAMA_SPEC_CKPT_NONE) {
                        llama_spec_ckpt_init(eng->ctx, ckpt_data, ckpt_mode, n_verify);
                    }
                    const bool ckpt_ok = (ckpt_mode != LLAMA_SPEC_CKPT_NONE) &&
                                         llama_spec_ckpt_save(eng->ctx, ckpt_data, 0);

                    batch.n_tokens = n_verify;
                    batch.token[0] = cur;
                    batch.pos[0] = n_past;
                    batch.n_seq_id[0] = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0] = 1;
                    for (int32_t j = 0; j < k_draft; ++j) {
                        batch.token[j + 1] = drafts[static_cast<size_t>(j)];
                        batch.pos[j + 1] = n_past + 1 + j;
                        batch.n_seq_id[j + 1] = 1;
                        batch.seq_id[j + 1][0] = 0;
                        batch.logits[j + 1] = 1;
                    }
                    if (llama_decode(eng->ctx, batch) != 0) {
                        llama_batch_free(batch);
                        return -6;
                    }

                    // 3. Exact lossless greedy verification.
                    ids.clear();
                    int32_t n_acc = 0;
                    for (int32_t j = 0; j <= k_draft; ++j) {
                        const float * vl = llama_get_logits_ith(eng->ctx, j);
                        if (!vl) {
                            llama_batch_free(batch);
                            return -5;
                        }
                        const llama_token tgt = oxide_argmax(vl, n_vocab);
                        ids.push_back(tgt);
                        if (j < k_draft && tgt == drafts[static_cast<size_t>(j)]) {
                            ++n_acc;
                        } else {
                            break;
                        }
                    }

                    // Copy accepted hidden states BEFORE restoring checkpoint.
                    const int32_t n_ids = static_cast<int32_t>(ids.size());
                    acc_hidden.resize(static_cast<size_t>(n_ids) * static_cast<size_t>(n_embd));
                    for (int32_t j = 0; j < n_ids; ++j) {
                        const float * he = llama_get_embeddings_ith(eng->ctx, j);
                        if (he) {
                            std::memcpy(acc_hidden.data() + static_cast<size_t>(j) * n_embd,
                                        he, static_cast<size_t>(n_embd) * sizeof(float));
                        }
                    }

                    // 4. Restore DeltaNet + KV cache on rejection.
                    if (n_acc < k_draft && ckpt_ok) {
                        const auto res = llama_spec_ckpt_restore_ex(
                            eng->ctx, ckpt_data, 0, n_past, n_acc);
                        if (res == LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED) {
                            batch.n_tokens = 1 + n_acc;
                            batch.token[0] = cur;
                            batch.pos[0] = n_past;
                            batch.n_seq_id[0] = 1;
                            batch.seq_id[0][0] = 0;
                            batch.logits[0] = 0;
                            for (int32_t j = 0; j < n_acc; ++j) {
                                batch.token[j + 1] = drafts[static_cast<size_t>(j)];
                                batch.pos[j + 1] = n_past + 1 + j;
                                batch.n_seq_id[j + 1] = 1;
                                batch.seq_id[j + 1][0] = 0;
                                batch.logits[j + 1] = 0;
                            }
                            if (llama_decode(eng->ctx, batch) != 0) {
                                llama_batch_free(batch);
                                return -6;
                            }
                        }
                    } else if (ckpt_ok) {
                        llama_spec_ckpt_discard(eng->ctx, ckpt_data);
                    }
                    auto ver_t1 = std::chrono::steady_clock::now();
                    verify_ms += std::chrono::duration<double, std::milli>(ver_t1 - ver_t0).count();

                    mtp_drafted += k_draft;
                    mtp_accepted += n_acc;
                    ++mtp_rounds;

                    // 5. Emit all accepted drafts + bonus token.
                    for (int32_t j = 0; j < n_ids; ++j) {
                        if (!emit_token(ids[static_cast<size_t>(j)])) {
                            done = true;
                            break;
                        }
                        if (n_gen >= max_tokens) {
                            done = true;
                            break;
                        }
                    }
                    const int32_t old_n_past = n_past;
                    n_past += n_ids;
                    cur = ids.back();

                    // 6. Update MTP KV cache & grab free 1st draft for next round.
                    if (!done && n_gen < max_tokens && n_past + 2 < n_ctx) {
                        auto upd_t0 = std::chrono::steady_clock::now();
                        llama_kv_cache_seq_rm(eng->ctx_mtp, 0, old_n_past + 1, -1);
                        batch.n_tokens = n_ids;
                        for (int32_t j = 0; j < n_ids; ++j) {
                            batch.token[j] = ids[static_cast<size_t>(j)];
                            batch.pos[j] = old_n_past + 1 + j;
                            batch.n_seq_id[j] = 1;
                            batch.seq_id[j][0] = 0;
                            batch.logits[j] = (j == n_ids - 1) ? 1 : 0;
                        }
                        llama_set_draft_input_hidden_state_copy(eng->ctx_mtp, acc_hidden.data(), acc_hidden.size());
                        llama_set_mtp_op_type(eng->ctx_mtp, MTP_OP_UPDATE_ACCEPTED);
                        if (llama_decode(eng->ctx_mtp, batch) == 0) {
                            const float * ul = llama_get_logits_ith(eng->ctx_mtp, n_ids - 1);
                            const float * ue = llama_get_embeddings_ith(eng->ctx_mtp, n_ids - 1);
                            if (ul && ue) {
                                cached_first_draft = oxide_argmax_with_margin(ul, n_vocab, &cached_first_margin);
                                std::memcpy(cached_first_hidden.data(), ue,
                                            static_cast<size_t>(n_embd) * sizeof(float));
                            }
                        }
                        llama_set_mtp_op_type(eng->ctx_mtp, MTP_OP_NONE);
                        auto upd_t1 = std::chrono::steady_clock::now();
                        mtp_ms += std::chrono::duration<double, std::milli>(upd_t1 - upd_t0).count();
                    }
                }
            }
        }
        auto tg_end = std::chrono::steady_clock::now();

        llama_batch_free(batch);

        if (stats) {
            stats->n_prompt = n_prompt_eval;
            stats->n_gen = n_gen;
            stats->pp_ms = std::chrono::duration<double, std::milli>(pp_end - pp_start).count();
            stats->tg_ms = std::chrono::duration<double, std::milli>(tg_end - tg_start).count();
            stats->mtp_drafted = mtp_drafted;
            stats->mtp_accepted = mtp_accepted;
            stats->mtp_rounds = mtp_rounds;
            stats->mtp_ms = mtp_ms;
            stats->verify_ms = verify_ms;
            stats->n_cached = n_common;
        }
        return 0;
    } catch (...) {
        return -7;
    }
}

extern "C" int32_t oxide_engine_generate_sampled(OxideEngine * eng,
                                                 const char * prompt,
                                                 int32_t max_tokens,
                                                 float temperature,
                                                 float top_p,
                                                 int32_t top_k,
                                                 float repeat_penalty,
                                                 int64_t seed,
                                                 const volatile int32_t * cancel_flag,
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
        stats->mtp_drafted = 0;
        stats->mtp_accepted = 0;
        stats->mtp_rounds = 0;
        stats->mtp_ms = 0.0;
        stats->verify_ms = 0.0;
        stats->n_cached = 0;
    }

    auto cancelled = [&]() -> bool {
        return cancel_flag != nullptr && *cancel_flag != 0;
    };
    int32_t n_cached_tokens = 0;
    int32_t sampled_mtp_drafted = 0;
    int32_t sampled_mtp_accepted = 0;
    int32_t sampled_mtp_rounds = 0;
    double sampled_mtp_ms = 0.0;
    double sampled_verify_ms = 0.0;
    auto write_stats = [&](int32_t n_prompt, int32_t n_gen, double pp_ms, double tg_ms) {
        if (stats) {
            stats->n_prompt = n_prompt;
            stats->n_gen = n_gen;
            stats->pp_ms = pp_ms;
            stats->tg_ms = tg_ms;
            stats->mtp_drafted = sampled_mtp_drafted;
            stats->mtp_accepted = sampled_mtp_accepted;
            stats->mtp_rounds = sampled_mtp_rounds;
            stats->mtp_ms = sampled_mtp_ms;
            stats->verify_ms = sampled_verify_ms;
            stats->n_cached = n_cached_tokens;
        }
    };

    try {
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

        // Multi-turn KV + DeltaNet/SSM prefix reuse:
        // 1) Pure append (`n_common == eng->last_tokens.size()`): skip seq_rm
        //    entirely so hybrid DeltaNet/SSM models (Qwen3.6/Qwen4) reuse their
        //    entire recurrent + KV state with zero rollback.
        // 2) Partial prefix (`0 < n_common < last_tokens.size()`): try seq_rm;
        //    on standard attention models this trims the suffix, while on
        //    recurrent models it returns false and safely falls back to clear.
        int32_t n_common = 0;
        const int32_t prev_len = static_cast<int32_t>(eng->last_tokens.size());
        const int32_t max_common = std::min<int32_t>(n_prompt - 1, prev_len);
        while (n_common < max_common &&
               tokens[static_cast<size_t>(n_common)] == eng->last_tokens[static_cast<size_t>(n_common)]) {
            ++n_common;
        }
        if (n_common > 0 && n_common == prev_len) {
            if (eng->ctx_mtp) {
                llama_kv_cache_clear(eng->ctx_mtp);
            }
        } else if (n_common > 0 && llama_kv_cache_seq_rm(eng->ctx, 0, n_common, -1)) {
            if (eng->ctx_mtp) {
                llama_kv_cache_clear(eng->ctx_mtp);
            }
        } else {
            n_common = 0;
            llama_kv_cache_clear(eng->ctx);
            if (eng->ctx_mtp) {
                llama_kv_cache_clear(eng->ctx_mtp);
            }
        }
        n_cached_tokens = n_common;
        eng->last_tokens.clear();

        const int32_t max_batch = std::max<int32_t>(1, std::min<int32_t>(128, n_ctx));
        llama_batch batch = llama_batch_init(max_batch, 0, 1);

        auto pp_start = std::chrono::steady_clock::now();
        int32_t pos = n_common;
        const int32_t n_prompt_eval = n_prompt - n_common;
        while (pos < n_prompt) {
            if (cancelled()) {
                auto pp_end = std::chrono::steady_clock::now();
                llama_batch_free(batch);
                write_stats(n_prompt_eval, 0,
                            std::chrono::duration<double, std::milli>(pp_end - pp_start).count(),
                            0.0);
                return 0;
            }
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
        const double pp_ms =
            std::chrono::duration<double, std::milli>(pp_end - pp_start).count();

        const llama_vocab * vocab = llama_model_get_vocab(eng->model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        const float * logits = llama_get_logits_ith(eng->ctx, -1);
        if (!logits) {
            llama_batch_free(batch);
            return -5;
        }

        const uint64_t rng_seed = (seed >= 0)
            ? static_cast<uint64_t>(seed)
            : (static_cast<uint64_t>(std::random_device{}()) ^
               static_cast<uint64_t>(
                   std::chrono::steady_clock::now().time_since_epoch().count()));
        std::mt19937_64 rng(rng_seed);
        std::vector<float> logits_copy;
        std::vector<int32_t> candidates;
        std::vector<float> probs;
        std::vector<llama_token> recent;
        recent.reserve(64);

        auto prepare_dist = [&](const float * src_logits,
                                const std::vector<llama_token> & rec,
                                int32_t & out_keep,
                                double & out_kept_sum) -> bool {
            logits_copy.assign(src_logits, src_logits + n_vocab);
            if (repeat_penalty > 1.0f && !rec.empty()) {
                std::vector<llama_token> seen;
                seen.reserve(rec.size());
                for (auto it = rec.rbegin(); it != rec.rend(); ++it) {
                    const llama_token t = *it;
                    if (t < 0 || t >= n_vocab) continue;
                    if (std::find(seen.begin(), seen.end(), t) != seen.end()) continue;
                    seen.push_back(t);
                    float & v = logits_copy[static_cast<size_t>(t)];
                    if (v > 0.0f) v /= repeat_penalty;
                    else v *= repeat_penalty;
                }
            }
            if (!(temperature > 0.0f)) {
                return false;
            }
            int32_t k = top_k > 0 ? top_k : 40;
            if (k > n_vocab) k = n_vocab;
            candidates.resize(static_cast<size_t>(n_vocab));
            for (int32_t i = 0; i < n_vocab; ++i) candidates[static_cast<size_t>(i)] = i;
            std::partial_sort(candidates.begin(), candidates.begin() + k, candidates.end(),
                              [&](int32_t a, int32_t b) {
                                  const float la = logits_copy[static_cast<size_t>(a)];
                                  const float lb = logits_copy[static_cast<size_t>(b)];
                                  return la != lb ? la > lb : a < b;
                              });
            const float max_logit = logits_copy[static_cast<size_t>(candidates[0])];
            probs.assign(static_cast<size_t>(k), 0.0f);
            double sum = 0.0;
            for (int32_t i = 0; i < k; ++i) {
                const float l = logits_copy[static_cast<size_t>(candidates[static_cast<size_t>(i)])];
                const double p = std::exp(static_cast<double>(l - max_logit) /
                                          static_cast<double>(temperature));
                probs[static_cast<size_t>(i)] = static_cast<float>(p);
                sum += p;
            }
            if (!(sum > 0.0) || !std::isfinite(sum)) {
                out_keep = 1;
                probs[0] = 1.0f;
                out_kept_sum = 1.0;
                return true;
            }
            for (int32_t i = 0; i < k; ++i) {
                probs[static_cast<size_t>(i)] = static_cast<float>(
                    static_cast<double>(probs[static_cast<size_t>(i)]) / sum);
            }
            float p_threshold = top_p;
            if (!(p_threshold > 0.0f) || p_threshold > 1.0f) p_threshold = 1.0f;
            int32_t keep = k;
            if (p_threshold < 1.0f) {
                double cum = 0.0;
                keep = 0;
                for (int32_t i = 0; i < k; ++i) {
                    cum += probs[static_cast<size_t>(i)];
                    keep = i + 1;
                    if (cum >= static_cast<double>(p_threshold)) break;
                }
                if (keep <= 0) keep = 1;
            }
            double kept_sum = 0.0;
            for (int32_t i = 0; i < keep; ++i) kept_sum += probs[static_cast<size_t>(i)];
            out_keep = keep;
            out_kept_sum = kept_sum;
            return true;
        };

        auto sample_next_with = [&](const float * src_logits,
                                    const std::vector<llama_token> & rec) -> llama_token {
            int32_t keep = 0;
            double kept_sum = 0.0;
            if (!prepare_dist(src_logits, rec, keep, kept_sum)) {
                return oxide_argmax(logits_copy.data(), n_vocab);
            }
            if (!(kept_sum > 0.0) || !std::isfinite(kept_sum)) {
                return static_cast<llama_token>(candidates[0]);
            }
            std::uniform_real_distribution<double> dist(0.0, kept_sum);
            const double r = dist(rng);
            double acc = 0.0;
            int32_t chosen = keep - 1;
            for (int32_t i = 0; i < keep; ++i) {
                acc += probs[static_cast<size_t>(i)];
                if (r < acc) {
                    chosen = i;
                    break;
                }
            }
            return static_cast<llama_token>(candidates[static_cast<size_t>(chosen)]);
        };

        auto sample_next = [&](const float * src_logits) -> llama_token {
            return sample_next_with(src_logits, recent);
        };

        // Exact lossless speculative rejection sampling for a deterministic
        // point-mass draft token `draft_tok` (q(draft_tok) = 1):
        //   accept with probability p(draft_tok);
        //   on reject, sample from residual p'(x) proportional to p(x) for x != draft_tok.
        auto verify_draft_token = [&](const float * src_logits,
                                      const std::vector<llama_token> & rec,
                                      llama_token draft_tok,
                                      bool & accepted) -> llama_token {
            int32_t keep = 0;
            double kept_sum = 0.0;
            if (!prepare_dist(src_logits, rec, keep, kept_sum)) {
                const llama_token tgt = oxide_argmax(logits_copy.data(), n_vocab);
                accepted = (tgt == draft_tok);
                return tgt;
            }
            if (!(kept_sum > 0.0) || !std::isfinite(kept_sum)) {
                const llama_token tgt = static_cast<llama_token>(candidates[0]);
                accepted = (tgt == draft_tok);
                return tgt;
            }
            int32_t draft_idx = -1;
            double p_draft = 0.0;
            for (int32_t i = 0; i < keep; ++i) {
                if (static_cast<llama_token>(candidates[static_cast<size_t>(i)]) == draft_tok) {
                    draft_idx = i;
                    p_draft = static_cast<double>(probs[static_cast<size_t>(i)]) / kept_sum;
                    break;
                }
            }
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            if (draft_idx >= 0 && u01(rng) < p_draft) {
                accepted = true;
                return draft_tok;
            }
            accepted = false;
            const double rem_sum = (draft_idx >= 0)
                ? (kept_sum - static_cast<double>(probs[static_cast<size_t>(draft_idx)]))
                : kept_sum;
            if (!(rem_sum > 0.0) || !std::isfinite(rem_sum)) {
                return static_cast<llama_token>(candidates[0]);
            }
            std::uniform_real_distribution<double> rdist(0.0, rem_sum);
            const double r = rdist(rng);
            double acc = 0.0;
            int32_t chosen = -1;
            for (int32_t i = 0; i < keep; ++i) {
                if (i == draft_idx) continue;
                chosen = i;
                acc += probs[static_cast<size_t>(i)];
                if (r < acc) break;
            }
            return static_cast<llama_token>(candidates[static_cast<size_t>(chosen >= 0 ? chosen : 0)]);
        };

        llama_token cur = sample_next(logits);
        std::vector<char> piece(256);
        int32_t n_gen = 0;

        auto emit_token = [&](llama_token tok) -> bool {
            if (llama_token_is_eog(eng->model, tok)) {
                return false;
            }
            int32_t plen = llama_token_to_piece(eng->model, tok, piece.data(),
                                                static_cast<int32_t>(piece.size()), 0, true);
            if (plen < 0) {
                piece.resize(static_cast<size_t>(-plen));
                plen = llama_token_to_piece(eng->model, tok, piece.data(),
                                            static_cast<int32_t>(piece.size()), 0, true);
            }
            if (plen > 0 && on_piece) {
                on_piece(ud, piece.data(), plen);
            }
            ++n_gen;
            if (recent.size() >= 64) {
                recent.erase(recent.begin());
            }
            recent.push_back(tok);
            return true;
        };

        std::vector<llama_token> decoded_tokens = tokens;
        const size_t safe_reserve = std::min<size_t>(
            static_cast<size_t>(n_prompt) + static_cast<size_t>(std::max<int32_t>(0, max_tokens)),
            static_cast<size_t>(llama_n_ctx(eng->ctx)));
        decoded_tokens.reserve(safe_reserve);

        auto tg_start = std::chrono::steady_clock::now();
        const bool use_draft_model = eng->draft_ctx != nullptr && eng->draft_max > 0;
        if (use_draft_model) {
            // True draft-model speculative decoding (sampled, lossless via rejection sampling).
            if (!cancelled() && max_tokens > 0 && emit_token(cur)) {
                int32_t n_past = n_prompt;

                if (!oxide_draft_sync_prompt(eng, tokens, max_batch)) {
                    llama_batch_free(batch);
                    return -6;
                }

                llama_ckpt_data ckpt_data{ LLAMA_CHECKPOINT_SPEC, 0, 0 };
                int ckpt_mode = llama_spec_ckpt_init(
                    eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_PER_STEP, eng->draft_max + 1);
                if (ckpt_mode == LLAMA_SPEC_CKPT_NONE) {
                    ckpt_mode = llama_spec_ckpt_init(
                        eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_AUTO, eng->draft_max + 1);
                }

                llama_ckpt_data dckpt_data{ LLAMA_CHECKPOINT_SPEC, 0, 0 };
                int dckpt_mode = llama_spec_ckpt_init(
                    eng->draft_ctx, dckpt_data, LLAMA_SPEC_CKPT_GPU_FALLBACK, eng->draft_max + 1);
                if (dckpt_mode == LLAMA_SPEC_CKPT_NONE) {
                    dckpt_mode = llama_spec_ckpt_init(
                        eng->draft_ctx, dckpt_data, LLAMA_SPEC_CKPT_AUTO, eng->draft_max + 1);
                }

                llama_batch dbatch = llama_batch_init(eng->draft_max + 2, 0, 1);
                std::vector<int32_t> drafts;
                drafts.reserve(static_cast<size_t>(eng->draft_max));
                std::vector<llama_token> ids;
                ids.reserve(static_cast<size_t>(eng->draft_max) + 1);

                bool done = false;
                bool draft_disabled = false;
                size_t draft_synced_len = 0;
                int32_t recent_rounds = 0;
                int32_t recent_drafted = 0;
                int32_t recent_accepted = 0;
                while (!done && !cancelled() && n_gen < max_tokens && n_past + 1 < n_ctx) {
                    const int32_t remaining = max_tokens - n_gen;
                    const int32_t max_d = std::min<int32_t>(
                        eng->draft_max,
                        std::min<int32_t>(remaining - 1, n_ctx - n_past - 2));

                    if (draft_disabled || max_d <= 0) {
                        batch.n_tokens = 1;
                        batch.token[0] = cur;
                        batch.pos[0] = n_past;
                        batch.n_seq_id[0] = 1;
                        batch.seq_id[0][0] = 0;
                        batch.logits[0] = 1;
                        if (llama_decode(eng->ctx, batch) != 0) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -6;
                        }
                        if (!draft_disabled) {
                            // Keep draft_ctx in sync.
                            dbatch.n_tokens = 1;
                            dbatch.token[0] = cur;
                            dbatch.pos[0] = n_past;
                            dbatch.n_seq_id[0] = 1;
                            dbatch.seq_id[0][0] = 0;
                            dbatch.logits[0] = 0;
                            if (llama_decode(eng->draft_ctx, dbatch) != 0) {
                                llama_batch_free(dbatch);
                                llama_batch_free(batch);
                                return -6;
                            }
                        }
                        decoded_tokens.push_back(cur);
                        ++n_past;
                        logits = llama_get_logits_ith(eng->ctx, -1);
                        if (!logits) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -5;
                        }
                        cur = sample_next(logits);
                        if (!emit_token(cur)) {
                            break;
                        }
                        continue;
                    }

                    auto mtp_t0 = std::chrono::steady_clock::now();
                    const bool dckpt_ok = (dckpt_mode != LLAMA_SPEC_CKPT_NONE) &&
                                          llama_spec_ckpt_save(eng->draft_ctx, dckpt_data, 0);
                    int32_t draft_decoded_len = 0;
                    const int32_t k_draft = oxide_draft_generate(
                        eng, cur, n_past, max_d, vocab, n_vocab, drafts, dbatch, &draft_decoded_len);
                    auto mtp_t1 = std::chrono::steady_clock::now();
                    sampled_mtp_ms += std::chrono::duration<double, std::milli>(mtp_t1 - mtp_t0).count();

                    if (k_draft <= 0) {
                        if (!oxide_draft_restore_and_sync(
                                eng, dckpt_mode, dckpt_data, dckpt_ok, n_past, cur, drafts, 0, draft_decoded_len, dbatch)) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -6;
                        }
                        batch.n_tokens = 1;
                        batch.token[0] = cur;
                        batch.pos[0] = n_past;
                        batch.n_seq_id[0] = 1;
                        batch.seq_id[0][0] = 0;
                        batch.logits[0] = 1;
                        if (llama_decode(eng->ctx, batch) != 0) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -6;
                        }
                        decoded_tokens.push_back(cur);
                        ++n_past;
                        logits = llama_get_logits_ith(eng->ctx, -1);
                        if (!logits) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -5;
                        }
                        cur = sample_next(logits);
                        if (!emit_token(cur)) {
                            break;
                        }
                        continue;
                    }

                    auto ver_t0 = std::chrono::steady_clock::now();
                    const int32_t n_verify = 1 + k_draft;
                    if (ckpt_mode != LLAMA_SPEC_CKPT_NONE) {
                        llama_spec_ckpt_init(eng->ctx, ckpt_data, ckpt_mode, n_verify);
                    }
                    const bool ckpt_ok = (ckpt_mode != LLAMA_SPEC_CKPT_NONE) &&
                                         llama_spec_ckpt_save(eng->ctx, ckpt_data, 0);

                    batch.n_tokens = n_verify;
                    batch.token[0] = cur;
                    batch.pos[0] = n_past;
                    batch.n_seq_id[0] = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0] = 1;
                    for (int32_t j = 0; j < k_draft; ++j) {
                        batch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                        batch.pos[j + 1] = n_past + 1 + j;
                        batch.n_seq_id[j + 1] = 1;
                        batch.seq_id[j + 1][0] = 0;
                        batch.logits[j + 1] = 1;
                    }
                    if (llama_decode(eng->ctx, batch) != 0) {
                        llama_batch_free(dbatch);
                        llama_batch_free(batch);
                        return -6;
                    }

                    ids.clear();
                    int32_t n_acc = 0;
                    std::vector<llama_token> spec_recent = recent;
                    for (int32_t j = 0; j <= k_draft; ++j) {
                        const float * vl = llama_get_logits_ith(eng->ctx, j);
                        if (!vl) {
                            llama_batch_free(dbatch);
                            llama_batch_free(batch);
                            return -5;
                        }
                        if (j < k_draft) {
                            bool accepted = false;
                            const llama_token draft_tok =
                                static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                            const llama_token tgt =
                                verify_draft_token(vl, spec_recent, draft_tok, accepted);
                            ids.push_back(tgt);
                            if (accepted) {
                                ++n_acc;
                                if (spec_recent.size() >= 64) spec_recent.erase(spec_recent.begin());
                                spec_recent.push_back(tgt);
                            } else {
                                break;
                            }
                        } else {
                            const llama_token bonus = sample_next_with(vl, spec_recent);
                            ids.push_back(bonus);
                        }
                    }

                    if (n_acc < k_draft) {
                        if (ckpt_ok) {
                            // Keep batch indices [0..n_acc] = [cur, d0..d_{n_acc-1}]
                            // at positions [n_past..n_past+n_acc].
                            const auto res = llama_spec_ckpt_restore_ex(
                                eng->ctx, ckpt_data, 0, n_past, n_acc);
                            if (res == LLAMA_SPEC_CKPT_RESTORE_FAILED) {
                                llama_batch_free(dbatch);
                                llama_batch_free(batch);
                                return -6;
                            }
                            if (res == LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED) {
                                batch.n_tokens = 1 + n_acc;
                                batch.token[0] = cur;
                                batch.pos[0] = n_past;
                                batch.n_seq_id[0] = 1;
                                batch.seq_id[0][0] = 0;
                                batch.logits[0] = 0;
                                for (int32_t j = 0; j < n_acc; ++j) {
                                    batch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                                    batch.pos[j + 1] = n_past + 1 + j;
                                    batch.n_seq_id[j + 1] = 1;
                                    batch.seq_id[j + 1][0] = 0;
                                    batch.logits[j + 1] = 0;
                                }
                                if (llama_decode(eng->ctx, batch) != 0) {
                                    llama_batch_free(dbatch);
                                    llama_batch_free(batch);
                                    return -6;
                                }
                            }
                        } else {
                            llama_kv_cache_seq_rm(eng->ctx, 0, n_past + 1 + n_acc, -1);
                        }
                    } else if (ckpt_ok) {
                        llama_spec_ckpt_discard(eng->ctx, ckpt_data);
                    }
                    if (!oxide_draft_restore_and_sync(
                            eng, dckpt_mode, dckpt_data, dckpt_ok, n_past, cur, drafts, n_acc, draft_decoded_len, dbatch)) {
                        llama_batch_free(dbatch);
                        llama_batch_free(batch);
                        return -6;
                    }
                    auto ver_t1 = std::chrono::steady_clock::now();
                    sampled_verify_ms += std::chrono::duration<double, std::milli>(ver_t1 - ver_t0).count();
                    sampled_mtp_rounds += 1;
                    sampled_mtp_drafted += k_draft;
                    sampled_mtp_accepted += n_acc;

                    decoded_tokens.push_back(cur);
                    for (int32_t j = 0; j < n_acc; ++j) {
                        decoded_tokens.push_back(static_cast<llama_token>(drafts[static_cast<size_t>(j)]));
                    }
                    n_past += n_acc + 1;

                    recent_rounds += 1;
                    recent_drafted += k_draft;
                    recent_accepted += n_acc;
                    if (recent_rounds >= 8) {
                        if (recent_drafted > 0 && recent_accepted * 100 < recent_drafted * 30) {
                            draft_disabled = true;
                            draft_synced_len = decoded_tokens.size();
                        }
                        recent_rounds = 0;
                        recent_drafted = 0;
                        recent_accepted = 0;
                    }

                    for (size_t j = 0; j < ids.size(); ++j) {
                        if (cancelled() || n_gen >= max_tokens) {
                            done = true;
                            break;
                        }
                        if (!emit_token(ids[j])) {
                            done = true;
                            break;
                        }
                        cur = ids[j];
                    }
                }

                if (draft_disabled) {
                    eng->draft_last_tokens.assign(
                        decoded_tokens.begin(),
                        decoded_tokens.begin() + static_cast<ptrdiff_t>(draft_synced_len));
                } else {
                    eng->draft_last_tokens = decoded_tokens;
                }
                llama_batch_free(dbatch);
            }
        } else if (eng->prompt_lookup_drafts > 0) {
            // Lossless Prompt-Lookup (n-gram) Speculative Decoding (both greedy & sampled).
            if (!cancelled() && max_tokens > 0 && emit_token(cur)) {
                int32_t n_past = n_prompt;
                std::vector<int32_t> history;
                history.reserve(static_cast<size_t>(n_prompt + max_tokens));
                for (int32_t pi = 0; pi < n_prompt; ++pi) {
                    history.push_back(static_cast<int32_t>(tokens[static_cast<size_t>(pi)]));
                }
                history.push_back(static_cast<int32_t>(cur));

                llama_ckpt_data ckpt_data{ LLAMA_CHECKPOINT_SPEC, 0, 0 };
                int ckpt_mode = llama_spec_ckpt_init(
                    eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_PER_STEP, eng->prompt_lookup_drafts + 1);
                if (ckpt_mode == LLAMA_SPEC_CKPT_NONE) {
                    ckpt_mode = llama_spec_ckpt_init(
                        eng->ctx, ckpt_data, LLAMA_SPEC_CKPT_AUTO, eng->prompt_lookup_drafts + 1);
                }

                std::vector<int32_t> drafts(static_cast<size_t>(eng->prompt_lookup_drafts));
                std::vector<llama_token> ids;
                ids.reserve(static_cast<size_t>(eng->prompt_lookup_drafts) + 1);

                bool done = false;
                while (!done && !cancelled() && n_gen < max_tokens && n_past + 1 < n_ctx) {
                    const int32_t remaining = max_tokens - n_gen;
                    const int32_t max_d = std::min<int32_t>(
                        eng->prompt_lookup_drafts,
                        std::min<int32_t>(remaining - 1, n_ctx - n_past - 2));
                    const int32_t k_draft = (max_d > 0)
                        ? oxide_prompt_lookup_draft(
                              history.data(),
                              static_cast<int32_t>(history.size()),
                              max_d,
                              drafts.data())
                        : 0;

                    if (k_draft <= 0) {
                        batch.n_tokens = 1;
                        batch.token[0] = cur;
                        batch.pos[0] = n_past;
                        batch.n_seq_id[0] = 1;
                        batch.seq_id[0][0] = 0;
                        batch.logits[0] = 1;
                        if (llama_decode(eng->ctx, batch) != 0) {
                            llama_batch_free(batch);
                            return -6;
                        }
                        decoded_tokens.push_back(cur);
                        ++n_past;
                        logits = llama_get_logits_ith(eng->ctx, -1);
                        if (!logits) {
                            llama_batch_free(batch);
                            return -5;
                        }
                        cur = sample_next(logits);
                        if (!emit_token(cur)) {
                            break;
                        }
                        history.push_back(static_cast<int32_t>(cur));
                        continue;
                    }

                    auto ver_t0 = std::chrono::steady_clock::now();
                    const int32_t n_verify = 1 + k_draft;
                    if (ckpt_mode != LLAMA_SPEC_CKPT_NONE) {
                        llama_spec_ckpt_init(eng->ctx, ckpt_data, ckpt_mode, n_verify);
                    }
                    const bool ckpt_ok = (ckpt_mode != LLAMA_SPEC_CKPT_NONE) &&
                                         llama_spec_ckpt_save(eng->ctx, ckpt_data, 0);

                    batch.n_tokens = n_verify;
                    batch.token[0] = cur;
                    batch.pos[0] = n_past;
                    batch.n_seq_id[0] = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0] = 1;
                    for (int32_t j = 0; j < k_draft; ++j) {
                        batch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                        batch.pos[j + 1] = n_past + 1 + j;
                        batch.n_seq_id[j + 1] = 1;
                        batch.seq_id[j + 1][0] = 0;
                        batch.logits[j + 1] = 1;
                    }
                    if (llama_decode(eng->ctx, batch) != 0) {
                        llama_batch_free(batch);
                        return -6;
                    }

                    ids.clear();
                    int32_t n_acc = 0;
                    std::vector<llama_token> spec_recent = recent;
                    for (int32_t j = 0; j <= k_draft; ++j) {
                        const float * vl = llama_get_logits_ith(eng->ctx, j);
                        if (!vl) {
                            llama_batch_free(batch);
                            return -5;
                        }
                        if (j < k_draft) {
                            bool accepted = false;
                            const llama_token draft_tok =
                                static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                            const llama_token tgt =
                                verify_draft_token(vl, spec_recent, draft_tok, accepted);
                            ids.push_back(tgt);
                            if (accepted) {
                                ++n_acc;
                                if (spec_recent.size() >= 64) spec_recent.erase(spec_recent.begin());
                                spec_recent.push_back(tgt);
                            } else {
                                break;
                            }
                        } else {
                            const llama_token bonus = sample_next_with(vl, spec_recent);
                            ids.push_back(bonus);
                        }
                    }

                    if (n_acc < k_draft) {
                        if (ckpt_ok) {
                            // Keep batch indices [0..n_acc] = [cur, d0..d_{n_acc-1}]
                            // at positions [n_past..n_past+n_acc].
                            const auto res = llama_spec_ckpt_restore_ex(
                                eng->ctx, ckpt_data, 0, n_past, n_acc);
                            if (res == LLAMA_SPEC_CKPT_RESTORE_FAILED) {
                                llama_batch_free(batch);
                                return -6;
                            }
                            if (res == LLAMA_SPEC_CKPT_RESTORE_BASE_REPLAY_REQUIRED) {
                                batch.n_tokens = 1 + n_acc;
                                batch.token[0] = cur;
                                batch.pos[0] = n_past;
                                batch.n_seq_id[0] = 1;
                                batch.seq_id[0][0] = 0;
                                batch.logits[0] = 0;
                                for (int32_t j = 0; j < n_acc; ++j) {
                                    batch.token[j + 1] = static_cast<llama_token>(drafts[static_cast<size_t>(j)]);
                                    batch.pos[j + 1] = n_past + 1 + j;
                                    batch.n_seq_id[j + 1] = 1;
                                    batch.seq_id[j + 1][0] = 0;
                                    batch.logits[j + 1] = 0;
                                }
                                if (llama_decode(eng->ctx, batch) != 0) {
                                    llama_batch_free(batch);
                                    return -6;
                                }
                            }
                        } else {
                            llama_kv_cache_seq_rm(eng->ctx, 0, n_past + n_acc + 1, -1);
                        }
                    } else if (ckpt_ok) {
                        llama_spec_ckpt_discard(eng->ctx, ckpt_data);
                    }
                    auto ver_t1 = std::chrono::steady_clock::now();
                    sampled_verify_ms += std::chrono::duration<double, std::milli>(ver_t1 - ver_t0).count();
                    sampled_mtp_rounds += 1;
                    sampled_mtp_drafted += k_draft;
                    sampled_mtp_accepted += n_acc;

                    decoded_tokens.push_back(cur);
                    for (int32_t j = 0; j < n_acc; ++j) {
                        decoded_tokens.push_back(static_cast<llama_token>(drafts[static_cast<size_t>(j)]));
                    }
                    n_past += n_acc + 1;

                    for (size_t j = 0; j < ids.size(); ++j) {
                        if (cancelled() || n_gen >= max_tokens) {
                            done = true;
                            break;
                        }
                        if (!emit_token(ids[j])) {
                            done = true;
                            break;
                        }
                        history.push_back(static_cast<int32_t>(ids[j]));
                        cur = ids[j];
                    }
                }
            }
        } else {
        for (int32_t i = 0; i < max_tokens; ++i) {
            if (cancelled()) {
                break;
            }
            if (!emit_token(cur)) {
                break;
            }
            if (i + 1 >= max_tokens || n_prompt + n_gen > n_ctx) {
                break;
            }
            if (cancelled()) {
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
            decoded_tokens.push_back(cur);
            logits = llama_get_logits_ith(eng->ctx, -1);
            if (!logits) {
                llama_batch_free(batch);
                return -5;
            }
            cur = sample_next(logits);
        }
        }
        auto tg_end = std::chrono::steady_clock::now();

        if (!cancelled()) {
            eng->last_tokens = std::move(decoded_tokens);
        }
        llama_batch_free(batch);
        write_stats(n_prompt_eval, n_gen, pp_ms,
                    std::chrono::duration<double, std::milli>(tg_end - tg_start).count());
        return 0;
    } catch (...) {
        return -7;
    }
}

extern "C" int32_t oxide_engine_tokenize(OxideEngine * eng, const char * text, bool add_bos,
                                         int32_t * out, int32_t cap) {
    if (!eng || !eng->model || !text || !out || cap < 0) {
        return -1;
    }
    try {
        const int32_t len = static_cast<int32_t>(std::strlen(text));
        const int32_t n = llama_tokenize(eng->model, text, len, out, cap, add_bos, true);
        if (n == 0) {
            return -1;
        }
        return n;
    } catch (...) {
        return -1;
    }
}

extern "C" int32_t oxide_engine_eval_logits(OxideEngine * eng, const int32_t * tokens, int32_t n_tokens,
                                            int32_t batch,
                                            bool (*on_logits)(void * ud, int32_t pos, const float * logits,
                                                              int32_t n_vocab),
                                            void * ud, double * out_ms) {
    if (!eng || !eng->model || !eng->ctx || !tokens || n_tokens <= 0 || !on_logits) {
        return -1;
    }
    try {
        const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(eng->ctx));
        if (n_tokens > n_ctx) {
            return -4;
        }
        const int32_t chunk_cap = std::clamp<int32_t>(batch, 1, 128);
        const llama_vocab * vocab = llama_model_get_vocab(eng->model);
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        if (n_vocab <= 0) {
            return -1;
        }

        llama_kv_cache_clear(eng->ctx);
        eng->last_tokens.clear();
        if (eng->ctx_mtp) {
            llama_kv_cache_clear(eng->ctx_mtp);
        }
        if (eng->draft_ctx) {
            llama_kv_cache_clear(eng->draft_ctx);
        }

        llama_batch eval_batch = llama_batch_init(chunk_cap, 0, 1);
        int32_t rc = 0;
        const auto t0 = std::chrono::steady_clock::now();
        int32_t pos = 0;
        while (pos < n_tokens) {
            const int32_t chunk = std::min<int32_t>(chunk_cap, n_tokens - pos);
            eval_batch.n_tokens = chunk;
            for (int32_t i = 0; i < chunk; ++i) {
                eval_batch.token[i] = tokens[pos + i];
                eval_batch.pos[i] = pos + i;
                eval_batch.n_seq_id[i] = 1;
                eval_batch.seq_id[i][0] = 0;
                eval_batch.logits[i] = 1;
            }
            if (llama_decode(eng->ctx, eval_batch) != 0) {
                rc = -3;
                break;
            }
            bool stop = false;
            for (int32_t i = 0; i < chunk; ++i) {
                const float * logits = llama_get_logits_ith(eng->ctx, i);
                if (!logits) {
                    rc = -5;
                    stop = true;
                    break;
                }
                if (!on_logits(ud, pos + i, logits, n_vocab)) {
                    rc = 1;
                    stop = true;
                    break;
                }
            }
            if (stop) {
                break;
            }
            pos += chunk;
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (out_ms) {
            *out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        }
        llama_batch_free(eval_batch);
        llama_kv_cache_clear(eng->ctx);
        eng->last_tokens.clear();
        if (eng->ctx_mtp) {
            llama_kv_cache_clear(eng->ctx_mtp);
        }
        if (eng->draft_ctx) {
            llama_kv_cache_clear(eng->draft_ctx);
        }
        return rc;
    } catch (...) {
        if (eng->ctx) {
            llama_kv_cache_clear(eng->ctx);
        }
        eng->last_tokens.clear();
        if (eng->ctx_mtp) {
            llama_kv_cache_clear(eng->ctx_mtp);
        }
        if (eng->draft_ctx) {
            llama_kv_cache_clear(eng->draft_ctx);
        }
        return -7;
    }
}
