#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#ifdef LLAMA_TEST_MODEL_METADATA
#include "../src/llama-model.h"
#include "../src/llama-model-loader.h"
#include "../src/llama-memory-recurrent.h"
#include "../src/models/models.h"
#endif

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
    bool   pos_invariant; // remove the dependency on the absolute position where weights allow it
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// SSMax scales Q by s * log(pos + 1) + b, a zero slope keeps it constant
static void fill_ssmax_s(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    if (params.pos_invariant) {
        std::fill(dst.begin(), dst.end(), 0.0f);
    } else {
        fill_normal(dst, name, params);
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssmax.weight", fill_ssmax_s      },
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --rpc <endpoints>        Add RPC servers (comma-separated host:port), must precede -b\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
#ifdef LLAMA_TEST_MODEL_METADATA
    LOG("  --qwen-gdn               Validate Qwen GDN metadata and run small CPU inference controls\n");
    LOG("  --indexer-metadata        Validate sparse indexer projection metadata\n");
    LOG("  --rwkv-shift-views           Validate RWKV last-token cache views\n");
    LOG("  --deepseek41-engram-metadata Validate DeepSeek41 Engram geometry\n");
    LOG("  --gemma4-ple-metadata     Validate Gemma4 PLE and shared KV geometry\n");
    LOG("  --kpool-metadata          Validate QSA and GLM k-pool metadata\n");
    LOG("  --dflash2-metadata       Validate DFlash2 selector lattice metadata\n");
    LOG("  --t5-bucket-metadata     Validate T5 relative attention buckets\n");
#endif
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// a CPU buffer type that is not host memory, e.g. experts read from a file on demand
// the base cannot be dereferenced, so a read through tensor->data crashes; the data is only accessible with set_tensor/get_tensor
static constexpr uintptr_t NON_HOST_BASE = 0x1000;

static uint8_t * non_host_data(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t offset) {
    return (uint8_t *) buffer->context + ((uintptr_t) tensor->data - NON_HOST_BASE) + offset;
}

static ggml_backend_buffer_type_t non_host_buffer_type() {
    static ggml_backend_buffer_i buffer_iface = {
        /* .free_buffer   = */ [](ggml_backend_buffer_t buffer) { free(buffer->context); },
        /* .get_base      = */ [](ggml_backend_buffer_t) { return (void *) NON_HOST_BASE; },
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
            memset(non_host_data(buffer, tensor, offset), value, size);
        },
        /* .set_tensor    = */ [](ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
            memcpy(non_host_data(buffer, tensor, offset), data, size);
        },
        /* .get_tensor    = */ [](ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
            memcpy(data, non_host_data(buffer, tensor, offset), size);
        },
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ [](ggml_backend_buffer_t buffer, uint8_t value) { memset(buffer->context, value, buffer->size); },
        /* .reset         = */ nullptr,
        /* .set_tensor_n  = */ nullptr,
        /* .get_tensor_n  = */ nullptr,
        /* .cpy_tensor_n  = */ nullptr,
    };
    static ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ [](ggml_backend_buffer_type_t) { return "NonHost"; },
            /* .alloc_buffer     = */ [](ggml_backend_buffer_type_t buft, size_t size) {
                return ggml_backend_buffer_init(buft, buffer_iface, calloc(1, size), size);
            },
            /* .alloc_buffer_n   = */ nullptr,
            /* .get_alignment    = */ [](ggml_backend_buffer_type_t) { return (size_t) 64; },
            /* .get_max_size     = */ nullptr,
            /* .get_alloc_size   = */ nullptr,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host          = */ nullptr,
        },
        /* .device  = */ ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU),
        /* .context = */ nullptr,
    };
    return &buft;
}

static bool supports_moe_cache(ggml_backend_dev_t dev) {
    ggml_init_params params = {
        /*.mem_size   =*/ 8*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * bank    = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 128, 5);
    ggml_tensor * experts = ggml_view_3d(ctx.get(), bank, 192, 128, 4, bank->nb[1], bank->nb[2], 0);
    ggml_tensor * cur     = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, 192, 2, 2);
    ggml_tensor * ids     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, 2, 2);

    return ggml_backend_dev_supports_op(dev, ggml_mul_mat_id(ctx.get(), experts, cur, ids));
}

// MoE archs that are also tested with the experts in host memory
static bool host_experts_test(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_INKLING2_LOOP:
            return true;
        default:
            return false;
    }
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_LLAMA4) {
        n_layer = 4; // hparams.n_no_rope_layer_step is hard-coded to 4
    } else if (arch == LLM_ARCH_MAION_CODER) {
        n_head = 4;
        n_layer = 4; // dense and MoE layers, each with local and full attention
    } else if (arch == LLM_ARCH_GEMMA4) {
        // TODO: expand coverage to both GQA and MQA (see https://github.com/ggml-org/llama.cpp/pull/31401#pullrequestreview-5710165130)
        n_head = 4;
        n_layer = 10; // last 5 layers reuse KV, both SWA and full attention
    } else if (arch == LLM_ARCH_GEMMA3N) {
        n_embd = 64;
        n_head = 1;
        n_ff   = 96;
        n_layer = 22; // hparams.n_layer_kv_from_start = 20 is hardcoded
    } else if (arch == LLM_ARCH_LFM3) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_DEEPSEEK4) {
        // head size 64 so that GPU flash attention kernels support the model
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 4;
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window-only, Engram, ratio-2 and ratio-1 sources, top-k reuse and a candidate-masked index layer
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    } else if (arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_LAGUNA) {
        n_embd = 160; // exercise per-head tensor split granularity with head size 80
    } else if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_RICURSIVE) {
        n_head = 4;
    } else if (arch == LLM_ARCH_AION) {
        n_head  = 6;
        n_layer = 4;
    } else if (arch == LLM_ARCH_LIMITE) {
        n_head  = 4;
        n_layer = 4; // dense connections on the last two layers
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_XING4_0) {
        n_embd = 128;
        n_head = 1;
        n_ff   = 192;
        if (arch == LLM_ARCH_GLM_LOOP) {
            n_layer = 5;
        }
        if (arch == LLM_ARCH_MISTRAL_LARGE4) {
            n_layer = 4; // cover NoPE, shared indexer and KV sharing layers
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            n_layer = 4; // dense + MoE across both sparse and sliding attention layers
        }
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads so that -sm tensor can split them and the MLA flash attention has GQA > 1
        n_embd = 128;
        n_head = 16;
        n_ff   = 192;
    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        n_layer = 3;
    } else if (arch == LLM_ARCH_METIS16) {
        n_layer = 4; // 2 passes over 2 physical layers, one attention and one Mamba-2
    } else if (arch == LLM_ARCH_CHAMELEON) {
        n_vocab = 10240;
    } else if (arch == LLM_ARCH_QWEN3TTS) {
        //n_vocab = 4096; // must be >= the hard-coded codec head size (3072)
        n_vocab = 3072; // TODO: should be 4096, but user code cannot get `n_vocab_out` yet [TAG_LLAMA_N_VOCAB_OUT]
    } else if (arch == LLM_ARCH_HRM_TEXT) {
        n_layer = 6; // 1 layer per stack x 2 h-cycles x (2 l-cycles + 1) cache slots
    } else if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_QWEN3) {
        n_head_kv = 1; // MQA coverage
    } else if (arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_AFMOE || arch == LLM_ARCH_MAION_CODER ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE || arch == LLM_ARCH_GEMMA4 || arch == LLM_ARCH_RICURSIVE ||
            arch == LLM_ARCH_ZAYA1 || arch == LLM_ARCH_MINICPM5_MOE || arch == LLM_ARCH_AION) {
        n_head_kv = 2; // GQA coverage
    }
    if (arch == LLM_ARCH_BEAM) {
        n_head    = 4;
        n_head_kv = 2;
        n_layer   = 4;
    }
    n_layer = std::max(n_layer, n_layer_min);
    const uint32_t n_embd_head = arch == LLM_ARCH_AION
        ? 64
        : (arch == LLM_ARCH_MINICPM5_MOE ? 2 : 1) * n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));

    if (arch == LLM_ARCH_K2_HORIZON) {
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_FAST, 128.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_YARN_BETA_SLOW,   4.0f);
    }

    if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
        std::vector<uint32_t> n_ff_per_layer;
        n_ff_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_ff_per_layer.push_back(il <= 1 ? 0 : n_ff);
        }
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff_per_layer);
    } else {
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    if (arch == LLM_ARCH_PLAMO2 || arch == LLM_ARCH_JAMBA || arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE ||
            arch == LLM_ARCH_GRANITE_HYBRID || arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_LFM2MOE || arch == LLM_ARCH_LFM3 ||
            arch == LLM_ARCH_KIMI_LINEAR || arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_KIMI_K3 || arch == LLM_ARCH_KIMI_K31 ||
            arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_HY_V4_FLASH || arch == LLM_ARCH_RAON1_MINI
            ) {
        GGML_ASSERT(n_layer >= 2);
        std::vector<uint32_t> n_head_per_layer;
        n_head_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // hy_v4_flash: the odd layers are sliding-window, with twice the heads
            // plamo2: the first layer is recurrent, like in the released models
            n_head_per_layer.push_back(arch == LLM_ARCH_HY_V4_FLASH
                    ? (il % 2 ? 2*n_head : n_head)
                    : (il == (arch == LLM_ARCH_PLAMO2 ? 0u : 1u) ? 0 : n_head));
        }
        // GLM5 next KDA heads come from the uniform head count, only head_count_kv is per layer.
        if (arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_RAON1_MINI) {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
            // the MLA cache holds one latent head
            for (uint32_t & n : n_head_per_layer) {
                n = std::min(n, uint32_t(1));
            }
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head_per_layer);
        }
        if (arch == LLM_ARCH_HY_V4_FLASH) {
            // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, uint32_t(1));
        } else {
            ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_per_layer);
        }
    } else if (arch == LLM_ARCH_METIS16) {
        // the layer types repeat in every pass
        std::vector<uint32_t> n_head_kv_per_layer;
        n_head_kv_per_layer.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 0 ? n_head_kv : 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv_per_layer);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(1) : n_head_kv);
    }

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);
    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head);
    } else if (arch == LLM_ARCH_PLAMO2) {
        // no heads on the first layer, the head size comes from the metadata
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
    } else if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,   n_embd_head/2);
    } else if (arch == LLM_ARCH_DEEPSEEK2
            || arch == LLM_ARCH_DEEPSEEK32
            || arch == LLM_ARCH_GLM_DSA
            || arch == LLM_ARCH_GLM_LOOP
            || arch == LLM_ARCH_DOTS3NOTE
            || arch == LLM_ARCH_KIMI_LINEAR
            || arch == LLM_ARCH_BAILINGMOE3
            || arch == LLM_ARCH_KIMI_K3
            || arch == LLM_ARCH_KIMI_K31
            || arch == LLM_ARCH_RAON1_MINI
            || arch == LLM_ARCH_GLM5_NEXT
            || arch == LLM_ARCH_HY_V4
            || arch == LLM_ARCH_HY_V4_FLASH
            || arch == LLM_ARCH_MISTRAL4
            || arch == LLM_ARCH_MISTRAL_LARGE4
            || arch == LLM_ARCH_XING4_0) {
        // GLM5 next MLA is nope only, the cache row is the compressed latent alone.
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(512) : uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       arch == LLM_ARCH_GLM5_NEXT ? uint32_t(0) : uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        if (arch == LLM_ARCH_DOTS3NOTE) {
            // SWA layers reuse the same MLA geometry as the full layers in this fixture
            ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,       uint32_t(576));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,     uint32_t(512));
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   uint32_t(192));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, uint32_t(128));
            ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,             10000.0f);
            // indexer on the full-attention layers (inverse of the swa pattern)
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
    } else if (arch == LLM_ARCH_MINIMAX_M3) {
        // partial rotary: n_rot must not exceed the indexer key length (64)
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
    }
    if (arch == LLM_ARCH_SENSENOVA_U1) {
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SPATIAL, 10000.0f);
    }

    if (arch == LLM_ARCH_XING4_0) {
        // Manifold-Constrained Hyper-Connections (MHC) multi-residual-stream blocks
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
    }
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LATENT_NORM_RMS_EPS,    1e-6f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) ? uint32_t(64) : uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    if (arch == LLM_ARCH_GLM_LOOP) {
        ms.add_kv(LLM_KV_LOOP_START, uint32_t(2));
        ms.add_kv(LLM_KV_LOOP_END,   uint32_t(4));
        ms.add_kv(LLM_KV_LOOP_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, std::vector<uint32_t>({1, 0, 1, 0, 0}));
    }
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    if (arch == LLM_ARCH_AION) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 0, 1, 1});
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE,                  32000.0f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_TYPE,               "yarn");
        ms.add_kv(LLM_KV_ROPE_SCALING_FACTOR,             16.0f);
        ms.add_kv(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN,       uint32_t(16));
    } else if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>{1, 1, 0, 0});
    } else if (arch == LLM_ARCH_GEMMA4) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,      n_embd/2);
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS,      uint32_t(5));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,        n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA,      n_embd_head);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,              10000.0f);
        // SWA pattern: every 5th layer is full attention (matches E2B layer_types)
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back((il + 1) % 5 != 0);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
    } else if (arch == LLM_ARCH_COHERE2MOE || arch == LLM_ARCH_MIMO2 || arch == LLM_ARCH_STEP35 || arch == LLM_ARCH_SPARK2_5 ||
            arch == LLM_ARCH_MUSE_GLIMMER || arch == LLM_ARCH_MUSE_SPARK || arch == LLM_ARCH_GRANITE_SWA || arch == LLM_ARCH_DOTS3NOTE ||
            arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_FLINT || arch == LLM_ARCH_BEAM || arch == LLM_ARCH_ERGO || arch == LLM_ARCH_RICURSIVE || arch == LLM_ARCH_DOMYN_EDGE ||
            arch == LLM_ARCH_HY_V4_FLASH) {
        std::vector<uint32_t> pattern;
        pattern.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            pattern.push_back(il % 2);
        }
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        if (arch == LLM_ARCH_FLINT || arch == LLM_ARCH_DOMYN_EDGE) {
            ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, pattern);
        }
        if (arch == LLM_ARCH_DOMYN_EDGE) {
            // SWA (rope) layers use a smaller head dim than the full-attention (nope) layers
            ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_SWA,   n_embd_head/2);
            ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, n_embd_head/2);
            ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT_SWA, n_embd_head/2);
        }
    } else if (arch == LLM_ARCH_LFM3) {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({0, 0, 1}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else if (arch == LLM_ARCH_QUARK) {
        // three local layers, then a global one
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>({1, 1, 1, 0}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,               10000.0f);
    } else {
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));
    }

    if (arch == LLM_ARCH_MUSE_SPARK) {
        ms.add_kv(LLM_KV_POST_NORM_EPS,           1e-5f);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,      10000.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING, 30.0f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,         n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_BIENENELFE1 || arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_RAON1_MINI) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON, 1e-5f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
    }

    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.
    if (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,  1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,             uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,            uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        ple_head_vocab_sizes);
    }

    // minimax-m3 keeps one indexer head per GQA head; the rest use a fixed 64 to match the fused
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   arch == LLM_ARCH_MINIMAX_M3 ? n_head : uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,
              arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    if (arch == LLM_ARCH_BAILINGMOE3) {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({8, 12, 12, 0}));
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the published files carry the VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({12, 10, 10, 0}));
    } else {
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));
    }

    if (arch == LLM_ARCH_HY_V4) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        // layer 0 must own an indexer, the odd layers share it
        std::vector<uint32_t> indexer_types;
        indexer_types.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
    }

    if (arch == LLM_ARCH_HY_V4_FLASH) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);
        // the indexer lives on the non-SWA layers, the even ones here
        {
            std::vector<uint32_t> indexer_types;
            indexer_types.reserve(n_layer);
            for (uint32_t il = 0; il < n_layer; il++) {
                indexer_types.push_back(il % 2 ? 0 : 1);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, indexer_types);
        }
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        {
            // the loader reads the bucket ranges as u64 arrays
            const std::vector<uint64_t> primes = {7, 11, 13, 17};
            std::vector<uint64_t> offsets;
            uint64_t base = 0;
            for (uint64_t p : primes) {
                offsets.push_back(base);
                base += p;
            }
            ms.add_kv(LLM_KV_PLE_LAYERS,                  std::vector<uint32_t>({1}));
            ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,              uint32_t(3));
            ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,         uint32_t(2));
            ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  uint32_t(32));
            // n_modules * ngram_size multipliers, odd as the reference derives them
            ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,       std::vector<uint64_t>({3, 5, 7}));
            ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,            offsets);
            ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,        primes);
            ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,         uint32_t(1));
            std::vector<int32_t> token_map(n_vocab);
            for (uint32_t t = 0; t < n_vocab; t++) {
                token_map[t] = (int32_t) t;
            }
            ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,            token_map);
        }
    }

    if (arch == LLM_ARCH_LLAMA4) {
        // NoPE layer in the middle instead of the default "every 4th layer", to exercise loading and the K-shift path with a non-default pattern
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN, std::vector<uint32_t>({1, 0, 1, 1}));
    }

    if (arch == LLM_ARCH_MISTRAL_LARGE4) {
        // layer 3 reads the KV cache of layer 2, both are NoPE
        ms.add_kv(LLM_KV_ATTENTION_ROPE_PATTERN,     std::vector<uint32_t>({1, 1, 0, 0}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,    std::vector<uint32_t>({1, 0, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP,    std::vector<uint32_t>({0, 1, 2, 2}));
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,    30.0f);
    }

    if (arch == LLM_ARCH_DEEPSEEK4) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 4, 128}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,          uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,            uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,             std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE,     160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,            std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,       std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS,  uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,              1.0e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                      uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                      10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                  1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                   true);
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                   std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,               uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,          uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER,   uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,        std::vector<uint64_t>({ 76632096046245ull, 4839876093313ull, 35959672319349ull,
                                                                               67716810739261ull, 51510806800915ull, 30921347202721ull }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,             std::vector<uint64_t>({0, 101, 204, 311, 420, 533, 660, 791}));
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,         std::vector<uint64_t>({101, 103, 107, 109, 113, 127, 131, 137}));
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,          uint32_t(2));
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,             token_map);
    }

    if (arch == LLM_ARCH_HRM_TEXT) {
        // 6 cache slots alias 2 physical blocks: 1 low-stack layer + 1 high-stack layer
        ms.add_kv(LLM_KV_HRM_LAYERS_PER_STACK, uint32_t(1));
        ms.add_kv(LLM_KV_HRM_H_CYCLES,         uint32_t(2));
        ms.add_kv(LLM_KV_HRM_L_CYCLES,         uint32_t(2));
    }

    if (arch == LLM_ARCH_MAPLE) {
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP, 7.0f);
    }

    if (arch == LLM_ARCH_RICURSIVE) {
        std::vector<float> swiglu_clamp;
        swiglu_clamp.reserve(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            // the random weight scales keep the FFN activations small, a small limit still clamps so the roundtrip checks the per-layer values
            swiglu_clamp.push_back(il % 3 == 1 ? 0.0f : 1e-3f);
        }
        ms.add_kv(LLM_KV_EMBEDDING_SCALE, 16.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP,    swiglu_clamp);
    }

    if (arch == LLM_ARCH_METIS16) {
        ms.add_kv(LLM_KV_METIS_PASS_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,         uint32_t(4));
        ms.add_kv(LLM_KV_METIS_MEMORY_LENGTH,            uint32_t(64));
        ms.add_kv(LLM_KV_METIS_ROUTE_LENGTH,             uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_PASS_LORA_RANK,       uint32_t(8));
        ms.add_kv(LLM_KV_METIS_CONTINUATION_LOGIT_LIMIT, 4.0f);
        ms.add_kv(LLM_KV_SSM_NORM_EPS,                   1e-5f);
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,                n_embd/2);
    }

    if (arch == LLM_ARCH_LIMITE) {
        ms.add_kv(LLM_KV_ATTENTION_SCALE,             0.1f);
        ms.add_kv(LLM_KV_ATTENTION_XSA_EPS,           1e-4f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SIGMOID_CAPPING, std::vector<float>({23.0f, 5.0f, 7.5f}));
        ms.add_kv(LLM_KV_MUDD_FEED_FORWARD_LENGTH,    uint32_t(8));
        ms.add_kv(LLM_KV_MUDD_TAP_COUNT,              uint32_t(2));
        ms.add_kv(LLM_KV_MUDD_TAP_INDICES,            std::vector<int32_t>({-1, -1, -1, -1, 0, 2, 1, 3}));
    }

    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, n_ff / 2);  // distinct from n_ff so a saver key-clobber surfaces on reload
        // a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(host_experts_test(arch) ? 64 : arch == LLM_ARCH_CLOVER_MOE ? 4 : 2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(arch == LLM_ARCH_ZAYA1 ? 1 : 2)); // ZAYA routes top-1
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_MELLUM:
                gating_func = 1;
                break;
            case LLM_ARCH_DEEPSEEK4:
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));
        if (arch == LLM_ARCH_FLINT) {
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
        }
        if (arch == LLM_ARCH_K2_HORIZON) {
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_COUNT,      uint32_t(2));
            ms.add_kv(LLM_KV_ATTENTION_VALUE_EXPERT_USED_COUNT, uint32_t(2));
        }
    }

    if (arch == LLM_ARCH_MINICPM5_MOE) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 3.66f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_BEAM) {
        ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
    }

    if (arch == LLM_ARCH_ERGO) {
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
    }

    if (arch == LLM_ARCH_MAION_CODER) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE, n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, std::vector<uint32_t>{n_ff, n_ff / 2, n_ff, n_ff});
    }

    if (arch == LLM_ARCH_ZONOS3) {
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,            n_embd / 2);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    }

    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_CLOVER_MOE || arch == LLM_ARCH_ZONOS3 ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(arch == LLM_ARCH_ZAYA1 ? 2 : 4)); // ZAYA CCA convs have kernel 2
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           arch == LLM_ARCH_PLAMO2 ? 0 : uint32_t(2));
    if (arch == LLM_ARCH_NEMOCHONK) {
        std::vector<uint32_t> kv(n_layer), ff(n_layer), ff_exp(n_layer);
        kv[1] = 1;
        ff[0] = ff_exp[1] = n_ff;
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, kv);
        ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, ff);
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_exp);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE,        n_head*64);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT, uint32_t(3));
        ms.add_kv(LLM_KV_ROUTER_BIAS_SPACE,     "logit");
        ms.add_kv(LLM_KV_MOE_LATENT_SIZE,       n_embd/2);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,  3.16f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,   true);
    }
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    if (arch == LLM_ARCH_BAILINGMOE3) {
        std::vector<float> clamp_exp;
        std::vector<float> clamp_shexp;
        for (uint32_t il = 0; il < n_layer; il++) {
            clamp_exp  .push_back(il % 2 ? 4.0f : 0.0f);
            clamp_shexp.push_back(il % 2 ? 5.0f : 0.0f);
        }
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,   clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP, clamp_shexp);
    }
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, bool pos_invariant = false) {
    GGML_ASSERT((gguf_ctx == nullptr) != (file == nullptr));
    llama_model_params model_params = llama_model_default_params();
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;

    tensor_data_params tensor_params = { seed, stdev, pos_invariant };
    llama_model_ptr model(gguf_ctx != nullptr ?
        llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        llama_model_load_from_file_ptr(file, model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER, bool encode = false,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t moe_cache_size = 0, const float moe_cache_cpu_share = 0.0f) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    if (!encode) {
        ctx_params.n_ubatch = 64;
    }
    if (moe_cache_size > 0) {
        // the MoE cache is only used for small ubatches
        ctx_params.moe_cache_size = moe_cache_size;
        ctx_params.moe_cache_cpu_share = moe_cache_cpu_share;
        ctx_params.n_ubatch = 2;
    }

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, bool encode = false) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (encode) {
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get())) {
            throw std::runtime_error("failed to encode batch");
        }
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

#ifdef LLAMA_TEST_MODEL_METADATA
// Exercise the model loader with metadata only, never allocating the
// malformed recurrent tensors. Valid controls use real CPU graph execution.
static int test_qwen_gdn_metadata(size_t seed, float stdev) {
    struct bad_dims {
        const char * name;
        uint32_t state, rank, group, inner, conv;
    };
    const bad_dims cases[] = {
        {"value-width-overflow", 65537, 65536, 1, 65536, 4},
        {"conv-width-overflow", 1, 2147483648u, 2147483648u, 2147483648u, 2},
        {"zero-history-channel-overflow", 1, 1431655766u, 1431655766u, 1431655766u, 1},
        {"kernel-width-overflow", 1, 1, 1, 1, 2147483648u},
        {"history-width-overflow", 128, 2, 2, 256, 5592407},
        {"state-width-overflow", 65536, 1, 1, 65536, 4},
        {"history-signed-width-overflow", 1, 1, 1, 1, uint32_t(INT32_MAX / 3 + 2)},
        {"state-signed-width-overflow", 32768, 3, 1, 98304, 2},
        {"mismatched-value-width", 128, 2, 2, 384, 4},
        {"nonintegral-head-groups", 128, 3, 2, 384, 4},
        {"zero-value-heads", 128, 0, 2, 256, 4},
    };
    bool ok = true;
    for (llm_arch arch : {LLM_ARCH_QWEN3NEXT, LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE, LLM_ARCH_QWEN4EXP}) {
        auto metadata = get_gguf_ctx(arch, arch != LLM_ARCH_QWEN35);
        auto params = llama_model_default_params();
        params.no_alloc = true;
        auto no_tensor_data = [](ggml_tensor *, void *) { GGML_ABORT("metadata test must not allocate tensors"); };
        auto load_metadata = [&](gguf_context * data) {
            std::vector<std::string> splits;
            llama_model_loader loader(data, no_tensor_data, nullptr, "", splits, nullptr,
                    params.load_mode, params.check_tensors, params.no_alloc, params.load_mtp, nullptr, nullptr);
            llama_model_ptr model(llama_model_create(loader, params));
            model->load_hparams(loader);
            return model;
        };
        {
            auto model = load_metadata(metadata.get());
            GGML_ASSERT(model);
            GGML_ASSERT(model->hparams.n_embd_r() == 2304);
            GGML_ASSERT(model->hparams.n_embd_s() == 32768);
        }
        // A one-tap convolution does not need a history row. This is a
        // valid metadata layout; replay of a one-tap window is separate.
        {
            auto no_history = get_gguf_ctx(arch, arch != LLM_ARCH_QWEN35);
            kv_writer ms(arch, no_history.get());
            ms.add_kv(LLM_KV_SSM_CONV_KERNEL, 1u);
            auto model = load_metadata(no_history.get());
            GGML_ASSERT(model->hparams.n_embd_r() == 0);
            GGML_ASSERT(model->hparams.n_embd_s() == 32768);
        }
        // The cache row accepts the largest three-channel history below INT32_MAX
        // without allocating that (deliberately impractical) tensor.
        {
            auto boundary = get_gguf_ctx(arch, arch != LLM_ARCH_QWEN35);
            kv_writer ms(arch, boundary.get());
            ms.add_kv(LLM_KV_SSM_STATE_SIZE, 1u);
            ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, 1u);
            ms.add_kv(LLM_KV_SSM_GROUP_COUNT, 1u);
            ms.add_kv(LLM_KV_SSM_INNER_SIZE, 1u);
            ms.add_kv(LLM_KV_SSM_CONV_KERNEL, uint32_t(INT32_MAX / 3 + 1));
            auto model = load_metadata(boundary.get());
            GGML_ASSERT(model->hparams.n_embd_r() == uint32_t(INT32_MAX / 3 * 3));
        }
        for (uint32_t rank : {2u, 4u}) {
            kv_writer ms(arch, metadata.get());
            ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, rank);
            ms.add_kv(LLM_KV_SSM_INNER_SIZE, rank * 128);
            auto [model, ctx] = get_model_and_ctx(metadata.get(), nullptr, seed, stdev, {});
            auto logits = get_logits(model.get(), ctx.get(), {1, 2, 3, 4, 5});
            GGML_ASSERT(!logits.empty());
            for (float x : logits) {
                GGML_ASSERT(std::isfinite(x));
            }
            auto report = [&](const char * layout, const std::vector<float> & values) {
                uint64_t hash = 1469598103934665603ull;
                for (float x : values) {
                    GGML_ASSERT(std::isfinite(x));
                    uint32_t bits;
                    std::memcpy(&bits, &x, sizeof(bits));
                    hash = (hash ^ bits) * 1099511628211ull;
                }
                printf("Qwen GDN control %s rank=%u %s %zu %016" PRIx64 "\n",
                        llama_arch_name(arch), rank, layout, values.size(), hash);
            };
            report("separate", logits);

            if (arch == LLM_ARCH_QWEN3NEXT) {
                // Its legacy QKVZ projection is interleaved by key group,
                // unlike the directly concatenated Qwen 3.5 projection.
                ctx.reset();
                ggml_context_ptr legacy(ggml_init({model->hparams.n_layer()*ggml_tensor_overhead(), nullptr, true}));
                GGML_ASSERT(legacy);
                struct projections {
                    ggml_tensor * dst;
                    ggml_tensor * qkv;
                    ggml_tensor * z;
                    ggml_tensor * original_ssm;
                    llama_layer * layer;
                };
                std::vector<projections> weights;
                for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
                    if (!model->hparams.is_recr(il)) {
                        continue;
                    }
                    auto & layer = model->layers[il];
                    GGML_ASSERT(layer.wqkv && layer.wqkv_gate);
                    auto * qkv = layer.wqkv;
                    auto * z = layer.wqkv_gate;
                    GGML_ASSERT(ggml_is_contiguous(qkv) && ggml_is_contiguous(z));
                    GGML_ASSERT(qkv->type == z->type && qkv->ne[0] == z->ne[0]);
                    auto * dst = ggml_new_tensor_2d(legacy.get(), qkv->type, qkv->ne[0], qkv->ne[1] + z->ne[1]);
                    ggml_format_name(dst, "test_qwen3next_legacy_%u", il);
                    weights.push_back({dst, qkv, z, layer.ssm_in, &layer});
                }
                GGML_ASSERT(!weights.empty());
                ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(legacy.get(), ggml_backend_cpu_buffer_type()));
                GGML_ASSERT(buffer);
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                const size_t groups = model->hparams.ssm_n_group;
                const size_t key = model->hparams.ssm_d_state;
                const size_t value = model->hparams.ssm_d_inner / groups;
                for (auto & w : weights) {
                    const size_t row = w.dst->nb[1];
                    GGML_ASSERT(w.qkv->nb[1] == row && w.z->nb[1] == row);
                    size_t offset = 0;
                    auto copy_rows = [&](const ggml_tensor * src, size_t first, size_t count) {
                        std::vector<uint8_t> bytes(count * row);
                        ggml_backend_tensor_get(src, bytes.data(), first * row, bytes.size());
                        ggml_backend_tensor_set(w.dst, bytes.data(), offset, bytes.size());
                        offset += bytes.size();
                    };
                    for (size_t group = 0; group < groups; ++group) {
                        copy_rows(w.qkv, group * key, key);
                        copy_rows(w.qkv, (groups + group) * key, key);
                        copy_rows(w.qkv, 2 * groups * key + group * value, value);
                        copy_rows(w.z, group * value, value);
                    }
                    GGML_ASSERT(offset == ggml_nbytes(w.dst));
                    w.layer->ssm_in = w.dst;
                    w.layer->wqkv = nullptr; // select the legacy graph
                    w.layer->wqkv_gate = nullptr;
                }
                auto cparams = llama_context_default_params();
                cparams.n_threads = cparams.n_threads_batch = 4;
                cparams.n_ubatch = 64;
                ctx.reset(llama_init_from_model(model.get(), cparams));
                GGML_ASSERT(ctx);
                auto legacy_logits = get_logits(model.get(), ctx.get(), {1, 2, 3, 4, 5});
                GGML_ASSERT(nmse(logits, legacy_logits) <= 1e-6);
                report("legacy-interleaved", legacy_logits);
                ctx.reset();
                for (auto & w : weights) {
                    w.layer->ssm_in = w.original_ssm;
                    w.layer->wqkv = w.qkv;
                    w.layer->wqkv_gate = w.z;
                }
                continue;
            }

            // The synthetic GGUF loader uses separate weights; construct the
            // exact packed [QKV|Z] weight from these same CPU tensors, then
            // reserve and execute a fresh graph through the fused path.
            ctx.reset();
            ggml_context_ptr packed(ggml_init({model->hparams.n_layer()*ggml_tensor_overhead(), nullptr, true}));
            GGML_ASSERT(packed);
            std::vector<ggml_tensor *> sources;
            for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
                if (!model->hparams.is_recr(il)) {
                    continue;
                }
                auto & layer = model->layers[il];
                GGML_ASSERT(!layer.wqkv_z && layer.wqkv && layer.wqkv_gate);
                GGML_ASSERT(ggml_is_contiguous(layer.wqkv) && ggml_is_contiguous(layer.wqkv_gate));
                GGML_ASSERT(layer.wqkv->type == layer.wqkv_gate->type && layer.wqkv->ne[0] == layer.wqkv_gate->ne[0]);
                layer.wqkv_z = ggml_new_tensor_2d(packed.get(), layer.wqkv->type, layer.wqkv->ne[0],
                        layer.wqkv->ne[1] + layer.wqkv_gate->ne[1]);
                ggml_format_name(layer.wqkv_z, "test_qkvz_%u", il);
                sources.push_back(layer.wqkv);
                sources.push_back(layer.wqkv_gate);
            }
            ggml_backend_buffer_ptr packed_buffer(ggml_backend_alloc_ctx_tensors_from_buft(packed.get(), ggml_backend_cpu_buffer_type()));
            GGML_ASSERT(packed_buffer);
            ggml_backend_buffer_set_usage(packed_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            size_t source_idx = 0;
            for (ggml_tensor * dst = ggml_get_first_tensor(packed.get()); dst; dst = ggml_get_next_tensor(packed.get(), dst)) {
                size_t offset = 0;
                for (uint32_t part = 0; part < 2; ++part) {
                    auto * src = sources.at(source_idx++);
                    std::vector<uint8_t> bytes(ggml_nbytes(src));
                    ggml_backend_tensor_get(src, bytes.data(), 0, bytes.size());
                    ggml_backend_tensor_set(dst, bytes.data(), offset, bytes.size());
                    offset += bytes.size();
                }
                GGML_ASSERT(offset == ggml_nbytes(dst));
            }
            auto cparams = llama_context_default_params();
            cparams.n_threads = cparams.n_threads_batch = 4;
            cparams.n_ubatch = 64;
            ctx.reset(llama_init_from_model(model.get(), cparams));
            GGML_ASSERT(ctx);
            auto fused_logits = get_logits(model.get(), ctx.get(), {1, 2, 3, 4, 5});
            GGML_ASSERT(nmse(logits, fused_logits) <= 1e-6);
            report("packed", fused_logits);
            ctx.reset();

        }
        for (const auto & d : cases) {
            auto malformed = get_gguf_ctx(arch, arch != LLM_ARCH_QWEN35);
            kv_writer ms(arch, malformed.get());
            ms.add_kv(LLM_KV_SSM_STATE_SIZE, d.state);
            ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, d.rank);
            ms.add_kv(LLM_KV_SSM_GROUP_COUNT, d.group);
            ms.add_kv(LLM_KV_SSM_INNER_SIZE, d.inner);
            ms.add_kv(LLM_KV_SSM_CONV_KERNEL, d.conv);
            llama_model_ptr accepted;
            try {
                accepted = load_metadata(malformed.get());
            } catch (const std::runtime_error & err) {
                const std::string message = err.what();
                GGML_ASSERT(message.find("Qwen gated delta net") != std::string::npos ||
                        (arch == LLM_ARCH_QWEN4EXP && d.rank == 0 && message.find("must be greater than zero") != std::string::npos));
                // The same recoverable metadata exception must be caught by
                // the public loader, before its tensor creation phase.
                llama_model_ptr rejected(llama_model_init_from_user(malformed.get(), no_tensor_data, nullptr, params));
                GGML_ASSERT(!rejected);
                continue;
            }
            fprintf(stderr, "%s accepted malformed %s: cache row widths conv=%u state=%u\n",
                    llama_arch_name(arch), d.name, accepted->hparams.n_embd_r(), accepted->hparams.n_embd_s());
            if (std::strcmp(d.name, "value-width-overflow") == 0) {
                // The old cache constructor allocates only a dummy buffer;
                // its shape is observable without materializing giant weights.
                llama_memory_recurrent memory(*accepted, true, GGML_TYPE_F32, GGML_TYPE_F32,
                        false, 1, 1, 0, false, [](int32_t il) { return il == 0; });
                fprintf(stderr, "actual noalloc cache state row=%" PRId64 ", required exact row=%" PRIu64 "\n",
                        memory.s_l[0]->ne[0], uint64_t(d.state)*d.inner);
            }
            ok = false;
        }
        if (arch == LLM_ARCH_QWEN4EXP) {
            continue; // its fixture requires a recurrent PLE layer; it already validates the interval
        }
        // Only the interval fallback uses modulo. An explicit recurrent
        // array must continue to take precedence, even with an unused zero interval.
        auto interval = get_gguf_ctx(arch, arch != LLM_ARCH_QWEN35);
        kv_writer iv(arch, interval.get());
        const std::string recurrent_key = llama_arch_kv_name(arch, LLM_KV_ATTENTION_RECURRENT_LAYERS);
        gguf_remove_key(interval.get(), recurrent_key.c_str());
        iv.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, 0u);
        bool rejected_interval = false;
        try {
            auto model = load_metadata(interval.get());
            (void) model;
        } catch (const std::runtime_error & err) {
            GGML_ASSERT(std::string(err.what()).find("full_attention_interval") != std::string::npos);
            rejected_interval = true;
        }
        GGML_ASSERT(rejected_interval);
        llama_model_ptr rejected(llama_model_init_from_user(interval.get(), no_tensor_data, nullptr, params));
        GGML_ASSERT(!rejected);
        iv.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, 1u);
        auto dense = load_metadata(interval.get());
        GGML_ASSERT(!dense->hparams.is_recr(0));
        gguf_remove_key(interval.get(), llama_arch_kv_name(arch, LLM_KV_FULL_ATTENTION_INTERVAL).c_str());
        auto fallback = load_metadata(interval.get());
        GGML_ASSERT(fallback->hparams.is_recr(0));
        iv.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, 0u);
        std::vector<uint32_t> explicit_pattern(fallback->hparams.n_layer_all, 0);
        explicit_pattern[0] = 1;
        iv.add_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS, explicit_pattern);
        auto explicit_model = load_metadata(interval.get());
        GGML_ASSERT(explicit_model->hparams.is_recr(0));
        if (arch == LLM_ARCH_QWEN3NEXT) {
            // Dense-only models never consume recurrent fields. Reaching
            // tensor creation with huge unused metadata must not perform
            // signed recurrent projection multiplications or allocate weights.
            auto dense_metadata = get_gguf_ctx(arch, true);
            kv_writer dm(arch, dense_metadata.get());
            dm.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, 1u);
            dm.add_kv(LLM_KV_SSM_STATE_SIZE, UINT32_MAX);
            dm.add_kv(LLM_KV_SSM_TIME_STEP_RANK, UINT32_MAX);
            dm.add_kv(LLM_KV_SSM_GROUP_COUNT, UINT32_MAX);
            llama_model_ptr dense_noalloc(llama_model_init_from_user(dense_metadata.get(), no_tensor_data, nullptr, params));
            GGML_ASSERT(dense_noalloc && !dense_noalloc->hparams.is_recr(0));

            // An explicitly recurrent draft layer must not circumvent the
            // trunk-only layout guard; the NextN graph uses dense attention.
            iv.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS, 1u);
            explicit_pattern[0] = 0;
            explicit_pattern.back() = 1;
            iv.add_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS, explicit_pattern);
            bool rejected_draft = false;
            try {
                auto model = load_metadata(interval.get());
                (void) model;
            } catch (const std::runtime_error & err) {
                GGML_ASSERT(std::string(err.what()).find("NextN layers must use full attention") != std::string::npos);
                rejected_draft = true;
            }
            GGML_ASSERT(rejected_draft);
            explicit_pattern.back() = 0;
            iv.add_kv(LLM_KV_ATTENTION_RECURRENT_LAYERS, explicit_pattern);
            auto dense_draft = load_metadata(interval.get());
            GGML_ASSERT(!dense_draft->hparams.is_recr(dense_draft->hparams.n_layer_all - 1));
        }
        printf("Qwen GDN interval controls %s passed\n", llama_arch_name(arch));
    }
    // Clover uses the same GDN convolution and cache geometry, but stores
    // its QKV and gate projections separately and requires a mixed topology.
    const llm_arch clover = LLM_ARCH_CLOVER_MOE;
    auto clover_params = llama_model_default_params();
    clover_params.no_alloc = true;
    auto no_clover_tensor_data = [](ggml_tensor *, void *) { GGML_ABORT("metadata test must not allocate tensors"); };
    auto clover_load_metadata = [&](gguf_context * data) {
        std::vector<std::string> splits;
        llama_model_loader loader(data, no_clover_tensor_data, nullptr, "", splits, nullptr,
                clover_params.load_mode, clover_params.check_tensors, clover_params.no_alloc, clover_params.load_mtp, nullptr, nullptr);
        llama_model_ptr model(llama_model_create(loader, clover_params));
        model->load_hparams(loader);
        return model;
    };
    const bad_dims clover_cases[] = {
        {"wrapped-convolution", 1, 1431655766u, 1431655766u, 1431655766u, 2},
        {"one-tap-wide-convolution", 1, 1431655766u, 1431655766u, 1431655766u, 1},
        {"kernel-width-overflow", 1, 1, 1, 1, 2147483648u},
        {"history-signed-width-overflow", 1, 1, 1, 1, uint32_t(INT32_MAX / 3 + 2)},
        {"history-unsigned-width-overflow", 128, 2, 2, 256, 5592407},
        {"state-signed-width-overflow", 32768, 3, 1, 98304, 2},
        {"state-unsigned-width-overflow", 65536, 1, 1, 65536, 4},
    };
    auto clover_metadata = get_gguf_ctx(clover, true);
    for (const auto & d : clover_cases) {
        kv_writer ms(clover, clover_metadata.get());
        ms.add_kv(LLM_KV_SSM_STATE_SIZE, d.state);
        ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, d.rank);
        ms.add_kv(LLM_KV_SSM_GROUP_COUNT, d.group);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE, d.inner);
        ms.add_kv(LLM_KV_SSM_CONV_KERNEL, d.conv);
        try {
            auto accepted = clover_load_metadata(clover_metadata.get());
            fprintf(stderr, "Clover accepted malformed %s: history=%u state=%u\n",
                    d.name, accepted->hparams.n_embd_r(), accepted->hparams.n_embd_s());
            if (std::strcmp(d.name, "wrapped-convolution") == 0) {
                // The signed physical check cannot identify a width that
                // has already wrapped in the metadata's uint32_t helper.
                llama_memory_recurrent memory(*accepted, true, GGML_TYPE_F32, GGML_TYPE_F32,
                        false, 1, 1, 0, false, [](int32_t il) { return il == 0; });
                fprintf(stderr, "Clover actual noalloc history=%" PRId64 ", required=%" PRIu64 "\n",
                        memory.r_l[0]->ne[0], uint64_t(3)*d.inner);
            }
            ok = false;
        } catch (const std::runtime_error & err) {
            GGML_ASSERT(std::strstr(err.what(), "Clover gated delta net") != nullptr);
            llama_model_ptr rejected(llama_model_init_from_user(clover_metadata.get(), no_clover_tensor_data, nullptr, clover_params));
            GGML_ASSERT(!rejected);
            printf("Clover rejected %s before tensor creation\n", d.name);
        }
    }
    {
        auto boundary = get_gguf_ctx(clover, true);
        kv_writer ms(clover, boundary.get());
        ms.add_kv(LLM_KV_SSM_STATE_SIZE, 1u);
        ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, 1u);
        ms.add_kv(LLM_KV_SSM_GROUP_COUNT, 1u);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE, 1u);
        ms.add_kv(LLM_KV_SSM_CONV_KERNEL, uint32_t(INT32_MAX / 3 + 1));
        auto model = clover_load_metadata(boundary.get());
        GGML_ASSERT(model->hparams.n_embd_r() == uint32_t(INT32_MAX / 3 * 3));
        ms.add_kv(LLM_KV_SSM_CONV_KERNEL, 1u);
        model = clover_load_metadata(boundary.get());
        GGML_ASSERT(model->hparams.n_embd_r() == 0 && model->hparams.n_embd_s() == 1);
    }
    for (uint32_t rank : {2u, 4u}) {
        auto normal = get_gguf_ctx(clover, true);
        kv_writer ms(clover, normal.get());
        ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK, rank);
        ms.add_kv(LLM_KV_SSM_INNER_SIZE, rank*128);
        auto [model, ctx] = get_model_and_ctx(normal.get(), nullptr, seed, stdev, {});
        auto values = get_logits(model.get(), ctx.get(), {1, 2, 3, 4, 5});
        GGML_ASSERT(!values.empty());
        uint64_t hash = 1469598103934665603ull;
        for (float x : values) {
            GGML_ASSERT(std::isfinite(x));
            uint32_t bits;
            std::memcpy(&bits, &x, sizeof(bits));
            hash = (hash ^ bits)*1099511628211ull;
        }
        printf("Clover GDN control rank=%u %zu %016" PRIx64 "\n", rank, values.size(), hash);
    }
    return ok ? 0 : 1;
}

// Verify real model metadata and virtual no-allocation tensor descriptors;
// malformed model data never needs to be materialized.
static int test_indexer_metadata(size_t seed, float stdev) {
    const llm_arch arches[] = {
        LLM_ARCH_DEEPSEEK32, LLM_ARCH_DOTS3NOTE, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_MINIMAX_M3,
    };
    struct geometry {
        const char * name;
        uint32_t heads, width;
        bool descriptor;
    };
    const geometry cases[] = {
        {"wrapped-projection", 65537, 65536, true},
        {"signed-projection-width", 32768, 65536, false},
        {"zero-head-count", 0, 128, false},
        {"zero-head-width", 64, 0, false},
        {"short-rotary-head", 64, 1, false},
    };
    bool ok = true;
    for (llm_arch arch : arches) {
        auto params = llama_model_default_params();
        params.no_alloc = true;
        auto no_data = [](ggml_tensor *, void *) { GGML_ABORT("metadata test must not allocate tensors"); };
        auto load_metadata = [&](gguf_context * data) {
            std::vector<std::string> splits;
            llama_model_loader loader(data, no_data, nullptr, "", splits, nullptr,
                    params.load_mode, params.check_tensors, params.no_alloc, params.load_mtp, nullptr, nullptr);
            llama_model_ptr model(llama_model_create(loader, params));
            model->load_hparams(loader);
            return model;
        };
        auto ordinary = get_gguf_ctx(arch, true);
        auto normal_metadata = load_metadata(ordinary.get());
        GGML_ASSERT(normal_metadata->hparams.indexer_n_head > 0 && normal_metadata->hparams.indexer_head_size > 0);
        for (const auto & c : cases) {
            auto data = get_gguf_ctx(arch, true);
            kv_writer ms(arch, data.get());
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, c.heads);
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, c.width);
            llama_model_ptr accepted;
            try {
                accepted = load_metadata(data.get());
            } catch (const std::runtime_error & err) {
                GGML_ASSERT(std::strstr(err.what(), "indexer") != nullptr);
                llama_model_ptr rejected(llama_model_init_from_user(data.get(), no_data, nullptr, params));
                GGML_ASSERT(!rejected);
                printf("%s rejected %s before tensors\n", llama_arch_name(arch), c.name);
                continue;
            }
            fprintf(stderr, "%s accepted malformed %s\n", llama_arch_name(arch), c.name);
            if (c.descriptor) {
                // A virtual model creates descriptors with a zero-byte
                // dummy buffer. The old flattened shape is observably wrong.
                llama_model_ptr virtual_model(llama_model_init_from_user(data.get(), no_data, nullptr, params));
                GGML_ASSERT(virtual_model);
                const ggml_tensor * projection = nullptr;
                for (const auto & layer : virtual_model->layers) {
                    projection = arch == LLM_ARCH_MINIMAX_M3 ? layer.index_q_proj : layer.indexer_attn_q_b;
                    if (projection) {
                        break;
                    }
                }
                GGML_ASSERT(projection);
                fprintf(stderr, "%s actual noalloc projection=%" PRId64 ", required=%" PRIu64 "\n",
                        llama_arch_name(arch), projection->ne[1], uint64_t(c.heads)*c.width);
            }
            ok = false;
        }

        {
            // Metadata-only near-boundary shape. Keep the architecture's
            // normal head count; do not allocate or compute the huge row.
            auto boundary = get_gguf_ctx(arch, true);
            kv_writer ms(arch, boundary.get());
            const uint32_t heads = normal_metadata->hparams.indexer_n_head;
            const uint32_t head_width = uint32_t(INT32_MAX) / heads;
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, head_width);
            auto accepted = load_metadata(boundary.get());
            GGML_ASSERT(uint64_t(accepted->hparams.indexer_n_head)*accepted->hparams.indexer_head_size ==
                        uint64_t(heads)*head_width);
            printf("%s valid signed projection boundary (metadata only)\n", llama_arch_name(arch));
        }
        if (arch == LLM_ARCH_MINIMAX_M3) {
            auto wrong_groups = get_gguf_ctx(arch, true);
            kv_writer ms(arch, wrong_groups.get());
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, normal_metadata->hparams.indexer_n_head + 1);
            try {
                auto accepted = load_metadata(wrong_groups.get());
                fprintf(stderr, "MiniMax-M3 accepted mismatched GQA indexer groups\n");
                ok = false;
            } catch (const std::runtime_error & err) {
                GGML_ASSERT(std::strstr(err.what(), "indexer requires one head per GQA group") != nullptr);
                llama_model_ptr rejected(llama_model_init_from_user(wrong_groups.get(), no_data, nullptr, params));
                GGML_ASSERT(!rejected);
                printf("MiniMax-M3 rejected mismatched GQA indexer groups before tensors\n");
            }
        }
        if (arch == LLM_ARCH_MINIMAX_M3 || arch == LLM_ARCH_DOTS3NOTE) {
            auto unused = get_gguf_ctx(arch, true);
            kv_writer ms(arch, unused.get());
            const uint32_t n_layer = normal_metadata->hparams.n_layer();
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES, std::vector<uint32_t>(n_layer, 0));
            if (arch == LLM_ARCH_DOTS3NOTE) {
                ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, std::vector<uint32_t>(n_layer, 1));
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, 0u);
            auto accepted = load_metadata(unused.get());
            GGML_ASSERT(accepted->hparams.indexer_n_head == 0);
            llama_model_ptr virtual_model(llama_model_init_from_user(unused.get(), no_data, nullptr, params));
            GGML_ASSERT(virtual_model);
            for (uint32_t il = 0; il < n_layer; ++il) {
                GGML_ASSERT(!virtual_model->layers[il].indexer_attn_q_b && !virtual_model->layers[il].index_q_proj);
            }
            printf("%s unused indexer metadata accepted with no projection tensors\n", llama_arch_name(arch));
        }

        // Real CPU controls: keep normal architecture-specific head geometry.
        auto [model, ctx] = get_model_and_ctx(ordinary.get(), nullptr, seed, stdev, {});
        const auto logits = get_logits(model.get(), ctx.get(), {1, 2, 3, 4, 5});
        GGML_ASSERT(!logits.empty());
        uint64_t hash = 1469598103934665603ull;
        for (const float x : logits) {
            GGML_ASSERT(std::isfinite(x));
            uint32_t bits;
            std::memcpy(&bits, &x, sizeof(bits));
            hash = (hash ^ bits)*1099511628211ull;
        }
        printf("Indexer control %s %zu %016" PRIx64 "\n", llama_arch_name(arch), logits.size(), hash);
    }
    return ok ? 0 : 1;
}

static int test_kpool_metadata(size_t seed, float stdev) {
    bool ok = true;
    for (llm_arch arch : {LLM_ARCH_QWEN4EXP, LLM_ARCH_GLM5_NEXT}) {
        auto params = llama_model_default_params();
        params.no_alloc = true;
        auto no_data = [](ggml_tensor *, void *) { GGML_ABORT("metadata test must not allocate tensors"); };
        auto load_metadata = [&](gguf_context * data) {
            std::vector<std::string> splits;
            llama_model_loader loader(data, no_data, nullptr, "", splits, nullptr,
                    params.load_mode, params.check_tensors, params.no_alloc, params.load_mtp, nullptr, nullptr);
            llama_model_ptr model(llama_model_create(loader, params));
            model->load_hparams(loader);
            return model;
        };
        auto ordinary = get_gguf_ctx(arch, true);
        auto normal = load_metadata(ordinary.get());
        const uint32_t n_layer = normal->hparams.n_layer_all;
        auto set_ratio = [&](gguf_context * data, uint32_t ratio, uint32_t budget) {
            kv_writer ms(arch, data);
            if (arch == LLM_ARCH_QWEN4EXP) {
                ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, ratio));
            } else {
                ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL, ratio);
            }
            ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K, budget);
        };
        auto bad = get_gguf_ctx(arch, true);
        set_ratio(bad.get(), 2147483649u, 2147483649u);
        try {
            auto accepted = load_metadata(bad.get());
            fprintf(stderr, "%s accepted k-pool ratio beyond signed positions\n", llama_arch_name(arch));
            ok = false;
        } catch (const std::runtime_error & err) {
            GGML_ASSERT(std::strstr(err.what(), "k-pool") != nullptr);
            llama_model_ptr rejected(llama_model_init_from_user(bad.get(), no_data, nullptr, params));
            GGML_ASSERT(!rejected);
            printf("%s rejected oversized k-pool ratio before tensor creation\n", llama_arch_name(arch));
        }
        auto broad = get_gguf_ctx(arch, true);
        set_ratio(broad.get(), 4, UINT32_MAX - 3);
        auto accepted = load_metadata(broad.get());
        GGML_ASSERT(accepted->hparams.indexer_top_k == UINT32_MAX - 3);
        if (arch == LLM_ARCH_QWEN4EXP) {
            auto unused = get_gguf_ctx(arch, true);
            set_ratio(unused.get(), 0, 4);
            auto disabled = load_metadata(unused.get());
            GGML_ASSERT(disabled->hparams.indexer_kpool == 0);
        }
        // Actual CPU graph with ordinary metadata; includes the real cached QSA/DSA pool path.
        auto [model, ctx] = get_model_and_ctx(ordinary.get(), nullptr, seed, stdev, {});
        const auto logits = get_logits(model.get(), ctx.get(), {1, 2, 3, 4, 5, 6, 7});
        GGML_ASSERT(!logits.empty());
        uint64_t hash = 1469598103934665603ull;
        for (float x : logits) {
            GGML_ASSERT(std::isfinite(x));
            uint32_t bits;
            std::memcpy(&bits, &x, sizeof(bits));
            hash = (hash ^ bits)*1099511628211ull;
        }
        printf("K-pool control %s %zu %016" PRIx64 "\n", llama_arch_name(arch), logits.size(), hash);
        auto [wide_model, wide_ctx] = get_model_and_ctx(broad.get(), nullptr, seed, stdev, {});
        const auto wide_logits = get_logits(wide_model.get(), wide_ctx.get(), {1, 2, 3, 4, 5, 6, 7});
        GGML_ASSERT(wide_logits == logits);
        printf("K-pool control %s large configured budget clamped to identical output\n", llama_arch_name(arch));
    }
    return ok ? 0 : 1;
}

static int test_gemma4_ple_metadata(size_t seed, float stdev) {
    constexpr llm_arch arch = LLM_ARCH_GEMMA4;
    auto params = llama_model_default_params();
    params.no_alloc = true;
    auto no_data = [](ggml_tensor *, void *) { GGML_ABORT("metadata test must not allocate tensors"); };
    auto load_metadata = [&](gguf_context * data) {
        std::vector<std::string> splits;
        llama_model_loader loader(data, no_data, nullptr, "", splits, nullptr,
                params.load_mode, params.check_tensors, params.no_alloc, params.load_mtp, nullptr, nullptr);
        llama_model_ptr model(llama_model_create(loader, params));
        model->load_hparams(loader);
        return model;
    };
    auto ordinary = get_gguf_ctx(arch, true);
    auto normal = load_metadata(ordinary.get());
    const uint32_t layers = normal->hparams.n_layer();
    bool ok = true;
    for (uint32_t width : {UINT32_MAX / layers + 1, uint32_t(INT32_MAX) / layers + 1}) {
        auto data = get_gguf_ctx(arch, true);
        kv_writer ms(arch, data.get());
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, width);
        try {
            auto accepted = load_metadata(data.get());
            fprintf(stderr, "Gemma4 accepted malformed PLE width=%" PRIu64 "\n", uint64_t(width)*layers);
            if (uint64_t(width)*layers > UINT32_MAX) {
                // Real descriptor creation with zero-byte dummy buffers, not a large allocation.
                llama_model_ptr virtual_model(llama_model_init_from_user(data.get(), no_data, nullptr, params));
                GGML_ASSERT(virtual_model && virtual_model->per_layer_tok_embd && virtual_model->per_layer_model_proj);
                fprintf(stderr, "Gemma4 actual PLE descriptors: %" PRId64 ", %" PRId64 ", required=%" PRIu64 "\n",
                        virtual_model->per_layer_tok_embd->ne[0], virtual_model->per_layer_model_proj->ne[1],
                        uint64_t(width)*layers);
            }
            ok = false;
        } catch (const std::runtime_error & err) {
            GGML_ASSERT(std::strstr(err.what(), "PLE") != nullptr);
            llama_model_ptr rejected(llama_model_init_from_user(data.get(), no_data, nullptr, params));
            GGML_ASSERT(!rejected);
            printf("Gemma4 rejected unsupported PLE width before tensor creation\n");
        }
    }
    for (uint32_t shared : {UINT32_MAX, layers - 1, layers}) {
        auto data = get_gguf_ctx(arch, true);
        kv_writer ms(arch, data.get());
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS, shared);
        try {
            auto accepted = load_metadata(data.get());
            fprintf(stderr, "Gemma4 accepted invalid KV sharing; own layers=%d\n", accepted->hparams.n_layer_kv_from_start);
            ok = false;
        } catch (const std::runtime_error & err) {
            GGML_ASSERT(std::strstr(err.what(), "shared KV") != nullptr);
            llama_model_ptr rejected(llama_model_init_from_user(data.get(), no_data, nullptr, params));
            GGML_ASSERT(!rejected);
            printf("Gemma4 rejected invalid shared KV layers before tensor creation\n");
        }
    }
    auto boundary = get_gguf_ctx(arch, true);
    kv_writer ms(arch, boundary.get());
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(INT32_MAX) / layers);
    auto accepted = load_metadata(boundary.get());
    GGML_ASSERT(accepted->hparams.n_embd_per_layer == uint32_t(INT32_MAX) / layers);
    printf("Gemma4 valid signed PLE boundary (metadata only)\n");
    for (uint32_t shared : {0u, layers - 2}) {
        auto data = get_gguf_ctx(arch, true);
        kv_writer ms(arch, data.get());
        ms.add_kv(LLM_KV_ATTENTION_SHARED_KV_LAYERS, shared);
        if (shared == layers - 2) {
            // Supply one owning layer of each attention kind at the boundary.
            std::vector<uint32_t> pattern(layers, 1);
            pattern[1] = 0;
            ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, pattern);
        }
        auto valid = load_metadata(data.get());
        GGML_ASSERT(valid->hparams.n_layer_kv_from_start == int32_t(layers - shared));
    }

    for (uint32_t width : {normal->hparams.n_embd_per_layer, 0u}) {
        auto data = get_gguf_ctx(arch, true);
        kv_writer ms(arch, data.get());
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, width);
        auto [model, ctx] = get_model_and_ctx(data.get(), nullptr, seed, stdev, {});
        const auto logits = get_logits(model.get(), ctx.get(), {1, 2, 3, 4, 5});
        GGML_ASSERT(!logits.empty());
        uint64_t hash = 1469598103934665603ull;
        for (float x : logits) {
            GGML_ASSERT(std::isfinite(x));
            uint32_t bits;
            std::memcpy(&bits, &x, sizeof(bits));
            hash = (hash ^ bits)*1099511628211ull;
        }
        printf("Gemma4 PLE control %u %zu %016" PRIx64 "\n", width, logits.size(), hash);
    }
    return ok ? 0 : 1;
}

static int test_deepseek41_engram_metadata(size_t seed, float stdev) {
    constexpr llm_arch arch = LLM_ARCH_DEEPSEEK41;
    auto params = llama_model_default_params();
    params.no_alloc = true;
    auto no_data = [](ggml_tensor *, void *) { GGML_ABORT("metadata test must not allocate tensors"); };
    auto load_metadata = [&](gguf_context * data) {
        std::vector<std::string> splits;
        llama_model_loader loader(data, no_data, nullptr, "", splits, nullptr,
                params.load_mode, params.check_tensors, params.no_alloc, params.load_mtp, nullptr, nullptr);
        llama_model_ptr model(llama_model_create(loader, params));
        model->load_hparams(loader);
        return model;
    };
    auto ordinary = get_gguf_ctx(arch, true);
    auto normal = load_metadata(ordinary.get());
    const uint32_t heads = normal->hparams.ple_n_heads;
    const uint32_t modules = normal->hparams.ple_n_modules;
    GGML_ASSERT(heads == 4 && modules == 2);
    bool ok = true;
    auto reject = [&](const char * name, const std::function<void(kv_writer &)> & edit, bool descriptor = false) {
        auto data = get_gguf_ctx(arch, true);
        kv_writer ms(arch, data.get());
        edit(ms);
        try {
            auto accepted = load_metadata(data.get());
            fprintf(stderr, "DeepSeek41 accepted malformed %s: width=%" PRIu64 ", first bucket=%u, first offset=%u\n",
                    name, uint64_t(accepted->hparams.ple_head_dim)*accepted->hparams.ple_n_heads,
                    accepted->hparams.ple_head_vocab_sizes[0], accepted->hparams.ple_head_offsets[0]);
            if (descriptor) {
                llama_model_ptr virtual_model(llama_model_init_from_user(data.get(), no_data, nullptr, params));
                GGML_ASSERT(virtual_model && virtual_model->layers[1].engram_kv);
                fprintf(stderr, "DeepSeek41 actual noalloc Engram projection width=%" PRId64 "\n",
                        virtual_model->layers[1].engram_kv->ne[0]);
            }
            ok = false;
        } catch (const std::runtime_error & err) {
            GGML_ASSERT(std::strstr(err.what(), "engram") != nullptr);
            llama_model_ptr rejected(llama_model_init_from_user(data.get(), no_data, nullptr, params));
            GGML_ASSERT(!rejected);
            printf("DeepSeek41 rejected %s before tensor creation\n", name);
        }
    };
    reject("wrapped flattened width", [&](kv_writer & ms) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, UINT32_MAX / heads + 1);
    }, true);
    reject("unsupported signed width", [&](kv_writer & ms) {
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(INT32_MAX) / heads + 1);
    });
    auto set_ranges = [&](kv_writer & ms, uint64_t offset, uint64_t buckets) {
        std::vector<uint64_t> offsets(normal->hparams.ple_head_offsets.begin(),
                normal->hparams.ple_head_offsets.begin() + heads*modules);
        std::vector<uint64_t> primes(normal->hparams.ple_head_vocab_sizes.begin(),
                normal->hparams.ple_head_vocab_sizes.begin() + heads*modules);
        offsets[0] = offset;
        primes[0] = buckets;
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS, offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES, primes);
    };
    reject("wrapped bucket range", [&](kv_writer & ms) {
        // Metadata-only: never invoke the hash with the malformed bucket count.
        const uint64_t buckets = uint64_t(UINT32_MAX) + 1;
        set_ranges(ms, UINT64_MAX - buckets + 1, buckets);
    });
    reject("wrapped offset range", [&](kv_writer & ms) { set_ranges(ms, UINT64_MAX, 2); });
    reject("zero bucket", [&](kv_writer & ms) { set_ranges(ms, 0, 0); });
    reject("oversized n-gram", [&](kv_writer & ms) { ms.add_kv(LLM_KV_PLE_NGRAM_SIZE, UINT32_MAX); });
    reject("oversized head count", [&](kv_writer & ms) { ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM, UINT32_MAX); });
    reject("zero head count", [&](kv_writer & ms) { ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM, 0u); });
    reject("too many modules", [&](kv_writer & ms) {
        ms.add_kv(LLM_KV_PLE_LAYERS, std::vector<uint32_t>({0, 1, 2, 3, 4, 5, 6}));
    });
    auto boundary = get_gguf_ctx(arch, true);
    kv_writer b(arch, boundary.get());
    b.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(INT32_MAX) / heads);
    set_ranges(b, uint64_t(INT32_MAX) - 2, 2);
    auto accepted = load_metadata(boundary.get());
    GGML_ASSERT(accepted->hparams.ple_head_dim == uint32_t(INT32_MAX) / heads);
    GGML_ASSERT(accepted->hparams.ple_head_offsets[0] == uint32_t(INT32_MAX) - 2);
    GGML_ASSERT(accepted->hparams.ple_head_vocab_sizes[0] == 2);
    printf("DeepSeek41 valid signed projection and bucket boundary (metadata only)\n");
    for (bool engram : {true, false}) {
        auto data = get_gguf_ctx(arch, true);
        if (!engram) {
            gguf_remove_key(data.get(), llama_arch_kv_name(arch, LLM_KV_PLE_LAYERS).c_str());
        }
        auto [model, ctx] = get_model_and_ctx(data.get(), nullptr, seed, stdev, {});
        GGML_ASSERT(bool(model->hparams.ple_n_heads) == engram);
        GGML_ASSERT(bool(model->per_layer_tok_embd) == engram);
        if (engram) {
            // Direct valid hash control for both modules and mixed rows.
            auto * dsv41 = static_cast<llama_model_deepseek41 *>(model.get());
            llama_token tokens[] = {1, 2, 3};
            llama_pos pos[] = {0, 1, 2};
            int8_t type[] = {0, 1, 0};
            llama_ubatch ubatch = {};
            ubatch.n_tokens = 3;
            ubatch.token = tokens;
            ubatch.pos = pos;
            ubatch.type = type;
            const std::vector<llama_token> prev = {-1, -1, -1, 1, 1, 2};
            uint64_t hash = 1469598103934665603ull;
            for (uint32_t e = 0; e < modules; ++e) {
                std::vector<int32_t> ids;
                dsv41->engram_hash(e, ubatch, prev, ids);
                GGML_ASSERT(ids.size() == heads*ubatch.n_tokens);
                for (size_t i = 0; i < ids.size(); ++i) {
                    const uint32_t h = e*heads + i%heads;
                    const uint32_t offset = normal->hparams.ple_head_offsets[h];
                    GGML_ASSERT(ids[i] >= 0 && uint32_t(ids[i]) >= offset &&
                                uint32_t(ids[i]) - offset < normal->hparams.ple_head_vocab_sizes[h]);
                    hash = (hash ^ uint32_t(ids[i]))*1099511628211ull;
                }
            }
            printf("DeepSeek41 valid mixed hash control %016" PRIx64 "\n", hash);
        }
        const auto logits = get_logits(model.get(), ctx.get(), {1, 2, 3, 4, 5});
        GGML_ASSERT(!logits.empty());
        uint64_t hash = 1469598103934665603ull;
        for (float x : logits) {
            GGML_ASSERT(std::isfinite(x));
            uint32_t bits;
            std::memcpy(&bits, &x, sizeof(bits));
            hash = (hash ^ bits)*1099511628211ull;
        }
        printf("DeepSeek41 Engram control %d %zu %016" PRIx64 "\n", engram, logits.size(), hash);
    }
    return ok ? 0 : 1;
}

// Execute the actual cache store on CPU, with different last-token rows
// in two sequences. The cells outside the destination must not change.
static bool test_rwkv_shift_store_cpu(uint32_t shifts, uint32_t nt) {
    constexpr uint32_t width = 128, n_seqs = 2, cache_head = 1;
    auto arch = shifts == 1 ? LLM_ARCH_RWKV6QWEN2 : LLM_ARCH_RWKV6;
    llama_model_ptr model(llama_model_create(arch, llama_model_default_params()));
    auto & hp = model->hparams;
    hp = {};
    hp.n_embd = width;
    hp.n_layer_all = 1;
    hp.token_shift_count = shifts;
    hp.wkv_head_size = 64;
    hp.n_head_arr[0] = hp.n_head_kv_arr[0] = 2;
    model->layers.resize(1);
    llama_ubatch ubatch = {};
    ubatch.n_seq_tokens = nt;
    ubatch.n_tokens = nt*n_seqs;
    ubatch.n_seqs = ubatch.n_seqs_unq = n_seqs;
    llama_memory_recurrent mem(*model, false, GGML_TYPE_F32, GGML_TYPE_F32, false, 4, 4, 0, false, nullptr);
    mem.head = cache_head;
    mem.n = n_seqs;
    llama_memory_recurrent_context mctx(&mem, {ubatch});
    llama_adapter_loras loras;
    llm_graph_result result(1024);
    llm_graph_params gp = {};
    gp.model = model.get();
    gp.ubatch = ubatch;
    gp.mctx = &mctx;
    gp.loras = &loras;
    gp.res = &result;
    llm_build_rwkv6_base builder(gp);
    auto * ctx = result.get_ctx();
    std::vector<ggml_tensor *> sources;
    ggml_tensor * tail = nullptr;
    for (uint32_t sh = 0; sh < shifts; ++sh) {
        auto * src = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, nt, n_seqs);
        sources.push_back(src);
        auto * last = builder.build_rwkv_token_shift_last(src);
        tail = tail ? ggml_concat(ctx, tail, last, 1) : last;
    }
    ggml_build_forward_expand(result.get_gf(), builder.build_rwkv_token_shift_store(tail, ubatch, 0));
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
    GGML_ASSERT(backend);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx, backend.get()));
    GGML_ASSERT(buffer);
    std::vector<float> expected;
    for (uint32_t seq = 0; seq < n_seqs; ++seq) {
        for (uint32_t sh = 0; sh < shifts; ++sh) {
            for (uint32_t i = 0; i < width; ++i) {
                expected.push_back(float(1 + i + 1000*seq + 100*nt*sh + width*(nt - 1)));
            }
        }
    }
    for (uint32_t sh = 0; sh < shifts; ++sh) {
        std::vector<float> values(width*nt*n_seqs);
        for (uint32_t seq = 0; seq < n_seqs; ++seq) {
            for (uint32_t i = 0; i < width*nt; ++i) {
                values[seq*width*nt + i] = float(1 + i + 1000*seq + 100*nt*sh);
            }
        }
        ggml_backend_tensor_set(sources[sh], values.data(), 0, ggml_nbytes(sources[sh]));
    }
    GGML_ASSERT(ggml_backend_graph_compute(backend.get(), result.get_gf()) == GGML_STATUS_SUCCESS);
    auto * cache = mctx.get_r_l(0);
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(cache, actual.data(), cache_head*cache->nb[1], actual.size()*sizeof(float));
    std::vector<float> neighbor(width*shifts);
    for (uint32_t cell : {0u, cache_head + n_seqs}) {
        ggml_backend_tensor_get(cache, neighbor.data(), cell*cache->nb[1], cache->nb[1]);
        GGML_ASSERT(std::all_of(neighbor.begin(), neighbor.end(), [](float f) { return f == 0.0f; }));
    }
    const bool ok = actual == expected;
    printf("RWKV CPU shift store channels=%u tokens=%u: %s\n", shifts, nt, ok ? "passed" : "incorrect sequence row");
    return ok;
}

// Build the actual architecture graphs using virtual model weights and a
// metadata-only recurrent cache. Wide cases never allocate tensor payloads.
static int test_rwkv_shift_views() {
    bool ok = true;
    const llm_arch arches[] = {LLM_ARCH_RWKV6, LLM_ARCH_RWKV6QWEN2, LLM_ARCH_RWKV7, LLM_ARCH_ARWKV7};
    for (llm_arch arch : arches) {
        auto data = get_gguf_ctx(arch, true);
        kv_writer ms(arch, data.get());
        const uint32_t shifts = arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV7 ? 2 : 1;
        ms.add_kv(LLM_KV_TOKEN_SHIFT_COUNT, shifts);
        ms.add_kv(LLM_KV_ATTENTION_DECAY_LORA_RANK, 8u);
        ms.add_kv(LLM_KV_ATTENTION_ICLR_LORA_RANK, 8u);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_RESIDUAL_MIX_LORA_RANK, 8u);
        ms.add_kv(LLM_KV_ATTENTION_GATE_LORA_RANK, 8u);
        auto mp = llama_model_default_params();
        mp.no_alloc = true;
        auto no_data = [](ggml_tensor *, void *) { GGML_ABORT("view test must not allocate model weights"); };
        llama_model_ptr model(llama_model_init_from_user(data.get(), no_data, nullptr, mp));
        GGML_ASSERT(model);
        // Virtual loader creates optional descriptors; Q-RWKV does not
        // carry a WKV6 first weight and uses the gated-linear path.
        if (arch == LLM_ARCH_RWKV6QWEN2) {
            for (auto & layer : model->layers) {
                layer.time_mix_first = nullptr;
            }
        }
        const uint32_t width = model->hparams.n_embd;
        for (uint32_t nt : {1u, 3u, UINT32_MAX / width + 2}) {
            if (nt > 3 && sizeof(size_t) < 8) {
                continue;
            }
            llama_ubatch ubatch = {};
            ubatch.n_seq_tokens = nt;
            ubatch.n_seqs = ubatch.n_seqs_unq = 2;
            ubatch.n_tokens = nt * ubatch.n_seqs;
            llama_token dummy = 1;
            ubatch.token = &dummy; // graph construction reads no token data
            llama_memory_recurrent mem(*model, true, GGML_TYPE_F32, GGML_TYPE_F32, false, 3, 3, 0, false, nullptr);
            mem.head = 1;
            mem.n = ubatch.n_seqs;
            llama_memory_recurrent_context mctx(&mem, {ubatch});
            llama_adapter_loras loras;
            llama_adapter_cvec cvec;
            llm_graph_result result(8192);
            ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr));
            GGML_ASSERT(backend);
            ggml_backend_t backend_raw = backend.get();
            ggml_backend_sched_ptr sched(ggml_backend_sched_new(&backend_raw, nullptr, 1, 8192, false, false));
            GGML_ASSERT(sched);
            llm_graph_params gp = {};
            gp.model = model.get();
            gp.ubatch = ubatch;
            gp.mctx = &mctx;
            gp.loras = &loras;
            gp.cvec = &cvec;
            gp.sched = sched.get();
            gp.backend_cpu = backend.get();
            gp.n_outputs = 1;
            gp.res = &result;
            std::vector<ggml_tensor *> norm;
            gp.cb = [&](const llama_ubatch &, ggml_tensor * cur, const char * name, int) {
                if (std::strcmp(name, "attn_norm") == 0 || (shifts == 2 && std::strcmp(name, "ffn_norm") == 0)) {
                    norm.push_back(cur);
                }
            };
            auto graph = model->build_arch_graph(gp);
            GGML_ASSERT(norm.size() == shifts*model->hparams.n_layer());
            auto * ctx = result.get_ctx();
            for (const auto * src : norm) {
                bool found = false;
                const size_t expected = size_t(nt - 1) * src->nb[1];
                for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
                    if (t->op == GGML_OP_VIEW && t->src[0] == src && t->ne[0] == width &&
                            t->ne[1] == 1 && t->ne[2] == ubatch.n_seqs) {
                        if (t->view_offs == expected) {
                            found = true;
                        } else if (nt > 3) {
                            fprintf(stderr, "%s actual shift offset=%zu, expected=%zu\n",
                                    llama_arch_name(arch), t->view_offs, expected);
                        }
                    }
                }
                if (!found) {
                    fprintf(stderr, "%s missing correct last-token view\n", llama_arch_name(arch));
                    ok = false;
                }
            }
            printf("%s shift views token count %u layers %u\n", llama_arch_name(arch), nt, model->hparams.n_layer());
        }
    }
    for (uint32_t shifts : {1u, 2u}) {
        for (uint32_t nt : {1u, 3u}) {
            ok = test_rwkv_shift_store_cpu(shifts, nt) && ok;
        }
    }
    return ok ? 0 : 1;
}

#endif

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret, ggml_backend_dev_t dev = nullptr) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            if (dev && i == i_embd_0 + 1) {
                ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
                auto * src = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, i_embd_1 - i_embd_0);
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
                GGML_ASSERT(buf);
                ggml_backend_tensor_set(src, embd.data(), 0, ggml_nbytes(src));

                const int32_t n = i_embd_1 - i - 1;
                GGML_ASSERT(llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n + 2) < 0);
                const int32_t first = llama_batch_ext_add_embd_tensor(batch.get(), 0, src, 1, n);
                GGML_ASSERT(first == (int32_t) (i - bounds[c]));
                for (int32_t j = 0; j < n; ++j) {
                    const llama_pos p = i + j;
                    const llama_pos pos[4] = { p, p, p, 0 };
                    llama_batch_ext_set_pos(batch.get(), first + j, pos);
                    llama_batch_ext_set_output_logits(batch.get(), first + j, true);
                }
                i += n - 1;
                continue;
            }
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_FLINT:
        case LLM_ARCH_ZAYA1:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_MAION_CODER:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_GROK:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_CLEF_OMNI:
        case LLM_ARCH_CLEF2:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLOVER_MOE:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_XING4_0:
        case LLM_ARCH_GLM4_MOE:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_GLM_LOOP:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_MINICPM5_MOE:
        case LLM_ARCH_BEAM:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_HY_V4:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_RND1:
        case LLM_ARCH_PADDLEOCR:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_KIMI_K31:
        case LLM_ARCH_RAON1_MINI:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_MISTRAL_LARGE4:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_MUSE_SPARK:
        case LLM_ARCH_BIENENELFE1:
        case LLM_ARCH_METIS16:
        case LLM_ARCH_ZONOS3:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_ERGO:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_K2_HORIZON:
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_GPTJ || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    if (arch == LLM_ARCH_CHAMELEON) {
        return false; // Only half-implemented and to be removed in the future.
    }
    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        return false; // FIXME CUDA backend crashes.
    }
    if (arch == LLM_ARCH_GRANITE_SWITCH) {
        return false; // FIXME adapter fixture
    }
    if (arch == LLM_ARCH_LLAMA_EMBED || arch == LLM_ARCH_GEMMA_EMBEDDING || arch == LLM_ARCH_GEMMA_EMBEDDING2 || arch == LLM_ARCH_T5ENCODER) {
        return false; // FIXME Embedding (?) models produce inconsistent results.
    }
    if (arch == LLM_ARCH_RWKV6 || arch == LLM_ARCH_RWKV6QWEN2 || arch == LLM_ARCH_RWKV7 || arch == LLM_ARCH_ARWKV7) {
        return false; // FIXME RWKV models hang indefinitely.
    }
    if (arch == LLM_ARCH_BERT || arch == LLM_ARCH_MODERN_BERT || arch == LLM_ARCH_NOMIC_BERT || arch == LLM_ARCH_NOMIC_BERT_MOE ||
            arch == LLM_ARCH_NEO_BERT || arch == LLM_ARCH_JINA_BERT_V2 || arch == LLM_ARCH_JINA_BERT_V3 || arch == LLM_ARCH_EUROBERT) {
        return false; // TODO vocab
    }
    if (arch == LLM_ARCH_KOKORO || arch == LLM_ARCH_TINY_VOCA) {
        return false; // TODO encoder without memory, a sequence must fit in one ubatch
    }
    if (arch == LLM_ARCH_PLM) {
        return false; // TODO tensor shapes
    }
    if (arch == LLM_ARCH_CLEF || arch == LLM_ARCH_CLEF_OMNI || arch == LLM_ARCH_CLEF2 || arch == LLM_ARCH_VLLM_DECISION2) {
        return false; // TODO decision head tensors
    }
    if (arch == LLM_ARCH_DEEPSEEK2OCR) {
        return false;
    }
    if (arch == LLM_ARCH_KOLIBRI1) {
        return false;
    }
    // FIXME: these hit scheduler/view-backed-output issues with WebGPU on CI.
#ifdef GGML_USE_WEBGPU
    if (arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA || arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_QWEN4EXP ||
            arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
        return false;
    }
#endif // GGML_USE_WEBGPU

    // FIXME: jamba produces incorrect output (~0.55 NMSE vs CPU) on the HIP
    // backend on RDNA3.5 (gfx1151); the SSM kernels need investigation.
#ifdef GGML_USE_HIP
    if (arch == LLM_ARCH_JAMBA) {
        return false;
    }
#endif // GGML_USE_HIP

    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        const llama_model_tensor_buft_override * experts; // where to keep the experts instead of the devices, see host_experts_test
        size_t                          moe_cache_size;
        float                           moe_cache_cpu_share;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, const llama_model_tensor_buft_override * experts = nullptr, size_t moe_cache_size = 0,
                float moe_cache_cpu_share = 0.0f)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), experts(experts), moe_cache_size(moe_cache_size),
              moe_cache_cpu_share(moe_cache_cpu_share) {}
    };

    const llama_model_tensor_buft_override host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    const llama_model_tensor_buft_override non_host_experts_overrides[] = {
        { LLM_FFN_EXPS_REGEX, non_host_buffer_type() },
        { nullptr, nullptr },
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    {
        std::vector<ggml_backend_dev_t> devices_meta;
        {
            const size_t device_count = ggml_backend_dev_count();
            for (size_t i = 0; i < device_count; i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
                    continue;
                }
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());

                // cpu-based devices cannot be used in tensor split mode
                if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
                    devices_meta.push_back(dev);
                }
            }
        }

        if (target_backend == nullptr) {
            dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        }

        // the ops that use the experts are offloaded to the first device and the scheduler copies the used experts
        if (!devices_meta.empty()) {
            dev_configs.emplace_back(devices_meta, "Host experts", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides);
            max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        }

        // the ops that use the host experts run on a GPU and read the experts from a cache
        // the cache has only a few slots (4 for 288 KiB experts), so the experts are evicted and uploaded again
        if (!devices_meta.empty()) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(devices_meta[0]);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // room for all the experts that are used, so after the first tokens every lookup is a hit
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, no eviction", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 4096*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // the cache reads the experts with ggml_backend_tensor_get
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, non-host", LLAMA_SPLIT_MODE_LAYER, non_host_experts_overrides, 1536*1024);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // once the cache is full, the CPU computes half of the misses from the host experts
                // the experts of the CPU read zero slots, which take part of the budget: 5 slots are left
                dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{devices_meta[0]}, "MoE cache, CPU share", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 2304*1024, 0.5f);
                max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                // each GPU caches the layers assigned to it, the budget is split between the GPUs
                if (devices_meta.size() > 1) {
                    dev_configs.emplace_back(devices_meta, "MoE cache, layer split", LLAMA_SPLIT_MODE_LAYER, host_experts_overrides, 1536*1024*devices_meta.size());
                    max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
                }
            }
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }

        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const std::string config_name = moe ? "MoE" : "Dense";
            // the router picks the same experts for every token (see fill_exp_probs_b) and the layers share the MoE cache:
            // the experts of 3 MoE layers do not fit, so the cache fills and evicts
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, moe && host_experts_test(arch) ? 4 : 0);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                if (dc.experts && (!moe || !host_experts_test(arch))) {
                    continue;
                }
                const llama_model_tensor_buft_override * overrides = dc.experts;

                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && dc.devs.empty()) ||
                    (dc.experts == non_host_experts_overrides && !supports_moe_cache(dc.devs[0]));
                bool test_executed = false;
                bool test_ok = true;
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, encode);
                        if (arch == LLM_ARCH_GLM_LOOP) {
                            GGML_ASSERT(llama_model_n_layer(model_and_ctx_cpu.first.get()) == 7);
                            GGML_ASSERT(llama_model_n_layer_offload(model_and_ctx_cpu.first.get()) == 5);
                        }
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, encode);
                    }
                    if (dc.split_mode != LLAMA_SPLIT_MODE_TENSOR || llama_arch_supports_sm_tensor(arch)) {
                        test_executed = true;
                        model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                        logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens, encode);
                        const double nmse_val = nmse(logits_cpu, logits_dev);
                        snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                        status_nmse = "\033[1;32mOK\033[0m";
                        // hrm_text repeats its stacks, which accumulates rounding error
                        const double nmse_max = arch == LLM_ARCH_HRM_TEXT ? 5e-4 : 1e-4;
                        if (nmse_val > nmse_max) {
                            test_ok = false;
                            status_nmse = "\033[1;31mFAIL\033[0m";
                        }

                        // chunked decode matches a single batch only with causal attention over a memory
                        llama_context * lctx_dev = model_and_ctx_dev.second.get();
                        if (!encode && llama_get_memory(lctx_dev) != nullptr) {
                            std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                            std::mt19937 gen(seed);
                            std::normal_distribution<float> dis(0.0f, stdev);
                            for (float & v : embd_mixed) {
                                v = dis(gen);
                            }
                            std::vector<float> logits_mixed;
                            std::vector<float> logits_chunks;
                            if (llama_arch_supports_mixed_batch(arch)) {
                                if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                    get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                    throw std::runtime_error("failed to decode mixed batch");
                                }
                                double nmse_mixed = nmse(logits_chunks, logits_mixed);
                                if ((arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_QWEN3VL || arch == LLM_ARCH_GEMMA4) && dc.split_mode == LLAMA_SPLIT_MODE_LAYER) {
                                    for (bool mixed : {false, true}) {
                                        if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, mixed, logits_mixed, dc.devs[0]) != 0) {
                                            throw std::runtime_error("failed to decode tensor embeddings");
                                        }
                                        nmse_mixed = std::max(nmse_mixed, nmse(logits_chunks, logits_mixed));
                                    }
                                }
                                snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                                status_mixed = "\033[1;32mOK\033[0m";
                                if (nmse_mixed > 1e-4) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            } else {
                                // must be rejected as an invalid batch, mute the expected error log
                                ud.verbosity = LOG_LEVEL_OUTPUT;
                                const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                                ud.verbosity = verbosity;
                                if (err != -1) {
                                    test_ok = false;
                                    status_mixed = "\033[1;31mFAIL\033[0m";
                                }
                            }
                        }

                        // runs after the mixed batch check, as it leaves the context with non-causal attention
                        if (!encode && !check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                            }
                            test_ok = false;
                        }

                        // the k-pool layout is updated in place when drafts are rejected
                        // TODO: the meta backend aborts with n_rs_seq > 0 (view of permuted tensor not implemented)
                        if ((arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_GLM_LOOP ||
                                 arch == LLM_ARCH_NEMOCHONK || ((arch == LLM_ARCH_LFM2 || arch == LLM_ARCH_CLOVER_MOE) && dc.devs.size() == 1 &&
                                 ggml_backend_dev_type(dc.devs[0]) == GGML_BACKEND_DEVICE_TYPE_CPU)) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                            const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                            if (!(nmse_rollback <= 1e-4)) {
                                if (test_ok) {
                                    status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                                }
                                test_ok = false;
                            }
                        }
                    }

                    if (llama_arch_supports_save(arch) && dc.split_mode != LLAMA_SPLIT_MODE_TENSOR) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        // FIXME: when adding a tensor to a gguf_context a copy is made, this changes the pointer which the meta backend
                        //     in turn uses to map the tensors to their simple equivalents - this is fundamentally incompatible
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, encode, overrides, dc.moe_cache_size, dc.moe_cache_cpu_share);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens, encode);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%7s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_EAGLE3 || arch == LLM_ARCH_DFLASH || arch == LLM_ARCH_GEMMA4_ASSISTANT) {
            continue;
        }
        const bool encode = arch == LLM_ARCH_T5 || arch == LLM_ARCH_COHERE_ASR_V2 || arch == LLM_ARCH_DREAM || arch == LLM_ARCH_LLADA || arch == LLM_ARCH_LLADA_MOE || arch == LLM_ARCH_RND1;
        if (encode) {
            continue;
        }
        for (int config = 0; config < 4; config++) {
            const bool moe  = config & 1;
            // YaRN scales the rotated dims by mscale, which the cached K already carries, a shift must only rotate
            const bool yarn = config & 2;
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = yarn ? (moe ? "MoE/Y" : "Dense/Y") : (moe ? "MoE" : "Dense");

            // the hidden states of the prefix depend on the absolute position:
            // hunyuan/maincoder apply q/k norm weights after RoPE
            // mistral-large4 SSMax is made constant via pos_invariant, so it uses the strict threshold
            const bool pos_dependent = arch == LLM_ARCH_HUNYUAN_MOE || arch == LLM_ARCH_HUNYUAN_DENSE || arch == LLM_ARCH_MAINCODER;
            const double thold = pos_dependent ? 1e-4 : 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            // smallthinker always ropes with 4
            const uint32_t n_layer_min = arch == LLM_ARCH_SMALLTHINKER ? 8 : 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            // a magnitude factor without YaRN, as in LongRoPE models
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_SCALING_ATTN_FACTOR).c_str(), 1.25f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER, nullptr, true);
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%7s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = yarn ? LLAMA_ROPE_SCALING_TYPE_YARN : LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// LLAMA4 reads the per-layer RoPE pattern from the GGUF: all-RoPE layouts (BOOL array as written by the converter,
// scalar UINT32 as written by llama-model-saver) must differ from the default "every 4th layer is NoPE", and the two encodings must agree
static int test_llama4_rope_pattern(const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(16, 128, seed);
    const std::string key = llama_arch_kv_name(LLM_ARCH_LLAMA4, LLM_KV_ATTENTION_ROPE_PATTERN);

    auto run = [&](const char * name, const std::function<void(gguf_context *)> & set_pattern) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_LLAMA4, true);
        gguf_remove_key(gguf_ctx.get(), key.c_str());
        set_pattern(gguf_ctx.get());
        auto mc = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
        std::vector<float> logits = get_logits(mc.first.get(), mc.second.get(), tokens);
        LOG_INF("%s: %s\n", __func__, name);
        return logits;
    };

    const uint8_t all_rope[4] = {1, 1, 1, 1};
    const std::vector<float> l_default = run("default", [](gguf_context *) {});
    const std::vector<float> l_bool    = run("BOOL array 1,1,1,1", [&](gguf_context * g) {
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_BOOL, all_rope, 4);
    });
    const std::vector<float> l_u32     = run("UINT32 scalar 1", [&](gguf_context * g) {
        gguf_set_val_u32(g, key.c_str(), 1);
    });
    const std::vector<float> l_mixed   = run("UINT32 array 1,0,1,1", [&](gguf_context * g) {
        const uint32_t v[4] = {1, 0, 1, 1};
        gguf_set_arr_data(g, key.c_str(), GGUF_TYPE_UINT32, v, 4);
    });

    const double nmse_enc     = nmse(l_bool, l_u32);
    const double nmse_default = nmse(l_default, l_bool);
    const double nmse_mixed   = nmse(l_mixed, l_bool);
    LOG("llama4 rope_pattern: nmse(BOOL, scalar) = %.2e, nmse(default, all-RoPE) = %.2e, nmse(1,0,1,1, all-RoPE) = %.2e\n",
        nmse_enc, nmse_default, nmse_mixed);

    size_t n_failed = 0;
    if (!(nmse_enc < 1e-10)) {
        LOG("FAIL: BOOL array and scalar UINT32 all-RoPE patterns disagree\n");
        n_failed++;
    }
    if (!(nmse_default > 1e-6)) {
        LOG("FAIL: all-RoPE pattern behaves like the default pattern (rope_pattern ignored?)\n");
        n_failed++;
    }
    if (!(nmse_mixed > 1e-6)) {
        LOG("FAIL: pattern 1,0,1,1 behaves like all-RoPE\n");
        n_failed++;
    }
    LOG(n_failed == 0 ? "Summary: llama4 rope_pattern test passed\n" : "Summary: llama4 rope_pattern test failed\n");

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

static bool add_rpc_devices(const std::string & endpoints) {
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (rpc_reg == nullptr) {
        LOG_ERR("%s: RPC backend not available\n", __func__);
        return false;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char * endpoint);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    if (add_server == nullptr) {
        LOG_ERR("%s: RPC backend has no ggml_backend_rpc_add_server\n", __func__);
        return false;
    }
    std::stringstream ss(endpoints);
    std::string endpoint;
    while (std::getline(ss, endpoint, ',')) {
        ggml_backend_reg_t reg = add_server(endpoint.c_str());
        if (reg == nullptr) {
            LOG_ERR("%s: failed to connect to RPC server %s\n", __func__, endpoint.c_str());
            return false;
        }
        ggml_backend_register(reg);
    }
    return true;
}

#ifdef LLAMA_TEST_MODEL_METADATA
static int test_t5_bucket_metadata() {
    struct test_case {
        llm_arch arch;
        uint32_t buckets;
        uint32_t decoder_layers;
        bool valid;
    };
    const test_case cases[] = {
        {LLM_ARCH_T5, 0, 4, false},
        {LLM_ARCH_T5, 3, 4, false},
        {LLM_ARCH_T5, 4, 4, true},
        {LLM_ARCH_T5, 32, 4, true},
        {LLM_ARCH_T5, 255, 4, true},
        {LLM_ARCH_T5, 256, 4, false},
        {LLM_ARCH_T5, 511, 0, true},
        {LLM_ARCH_T5, 512, 0, false},
        {LLM_ARCH_T5ENCODER, 3, 0, false},
        {LLM_ARCH_T5ENCODER, 32, 0, true},
        {LLM_ARCH_T5ENCODER, 511, 0, true},
        {LLM_ARCH_T5ENCODER, 512, 0, false},
        {LLM_ARCH_T5ENCODER, UINT32_MAX, 0, false},
    };
    bool ok = true;
    for (const auto & c : cases) {
        auto common = get_gguf_ctx(c.arch, false);
        gguf_context_ptr data(gguf_init_empty());
        gguf_set_kv(data.get(), common.get());
        kv_writer ms(c.arch, data.get());
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, c.buckets);
        if (c.arch == LLM_ARCH_T5) {
            ms.add_kv(LLM_KV_DECODER_BLOCK_COUNT, c.decoder_layers);
        }

        // Metadata-only file: no large tensors or allocations.
        const auto close_file = [](FILE * f) { fclose(f); };
        std::unique_ptr<FILE, decltype(close_file)> file(tmpfile(), close_file);
        GGML_ASSERT(file && gguf_write_to_file_ptr(data.get(), file.get(), false));
        std::rewind(file.get());
        auto params = llama_model_default_params();
        params.no_alloc = true;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        std::vector<std::string> splits;
        bool accepted = false;
        try {
            llama_model_loader loader(nullptr, nullptr, nullptr, "", splits, file.get(),
                    params.load_mode, params.check_tensors, params.no_alloc, params.load_mtp, nullptr, nullptr);
            llama_model_ptr model(llama_model_create(loader, params));
            model->load_hparams(loader);
            accepted = true;
            GGML_ASSERT(model->hparams.n_rel_attn_bkts == c.buckets);
        } catch (const std::runtime_error & err) {
            if (std::string(err.what()).find("invalid relative attention bucket count") == std::string::npos) {
                fprintf(stderr, "unexpected metadata error: %s\n", err.what());
                return 1;
            }
        }
        const bool pass = accepted == c.valid;
        printf("T5 relative bucket metadata count=%" PRIu32 " decoder=%" PRIu32 " accepted=%d expected=%d %s\n",
                c.buckets, c.decoder_layers, accepted, c.valid, pass ? "OK" : "FAIL");
        ok &= pass;
    }
    // Exercise the encoder-only architecture directly; the generic model
    // comparison does not cover encoder-only embeddings.
    auto data = get_gguf_ctx(LLM_ARCH_T5ENCODER, false);
    auto model = get_model(data.get(), nullptr, 1, 0.1f, {}, LLAMA_SPLIT_MODE_LAYER, nullptr);
    auto params = llama_context_default_params();
    params.n_ctx = 0;
    params.n_threads = params.n_threads_batch = 4;
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    llama_context_ptr ctx(llama_init_from_model(model.get(), params));
    GGML_ASSERT(ctx);
    const auto tokens = get_tokens(16, 128, 1);
    common_batch batch(ctx.get());
    for (int pos = 0; pos < int(tokens.size()); ++pos) {
        batch.add(tokens[pos], pos, 0, true);
    }
    GGML_ASSERT(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_ENCODE, batch.get()) == 0);
    const size_t width = llama_model_n_embd(model.get());
    bool nonzero = false;
    for (int pos = 0; pos < int(tokens.size()); ++pos) {
        const float * embd = llama_get_embeddings_ith(ctx.get(), pos);
        GGML_ASSERT(embd);
        for (size_t j = 0; j < width; ++j) {
            GGML_ASSERT(std::isfinite(embd[j]));
            nonzero |= embd[j] != 0.0f;
        }
    }
    GGML_ASSERT(nonzero);
    printf("T5 encoder-only: %zu finite embedding values OK\n", tokens.size() * width);
    return ok ? 0 : 1;
}

static int test_dflash2_metadata() {
    const auto arch = LLM_ARCH_DFLASH;
    struct test_case {
        uint32_t top_k;
        bool selector;
        bool valid;
    };
    const test_case cases[] = {
        {1, true, true},
        {15, true, true}, // 15 * 16 <= 256 hidden elements
        {16, true, false},
        {65536, true, false},
        {UINT32_MAX, true, false},
        {0, false, true}, // the original DFlash variant has no selector lattice
    };
    bool ok = true;
    for (const auto & c : cases) {
        auto common = get_gguf_ctx(arch, false);
        gguf_context_ptr data(gguf_init_empty());
        gguf_set_kv(data.get(), common.get());
        kv_writer ms(arch, data.get());
        gguf_remove_key(data.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_KV_LORA_RANK).c_str());
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW, 0u);
        ms.add_kv(LLM_KV_TARGET_LAYERS, std::vector<int32_t>{0});
        ms.add_kv(LLM_KV_DFLASH_BLOCK_SIZE, 4u);
        ms.add_kv(LLM_KV_DFLASH_CONV_KERNEL_SIZE, 3u);
        ms.add_kv(LLM_KV_DFLASH_CONV_GROUP_SIZE, 16u);
        ms.add_kv(LLM_KV_DFLASH_SELECTOR_RANK, 8u);
        ms.add_kv(LLM_KV_DFLASH_SELECTOR_TOP_K, c.top_k);

        // A real, tiny tensor descriptor distinguishes the DFlash2 variant.
        // Only the metadata loader is exercised; no model tensors are allocated.
        ggml_context_ptr tensor_ctx(ggml_init({ggml_tensor_overhead() + 256 * 8 * sizeof(float) + 64, nullptr, false}));
        if (c.selector) {
            auto * marker = ggml_new_tensor_2d(tensor_ctx.get(), GGML_TYPE_F32, 256, 8);
            ggml_set_name(marker, "selector_hidden.weight");
            std::memset(marker->data, 0, ggml_nbytes(marker));
            gguf_add_tensor(data.get(), marker);
        }

        const auto close_file = [](FILE * f) { fclose(f); };
        std::unique_ptr<FILE, decltype(close_file)> file(tmpfile(), close_file);
        GGML_ASSERT(file && gguf_write_to_file_ptr(data.get(), file.get(), false));
        std::rewind(file.get());
        auto params = llama_model_default_params();
        params.no_alloc = true;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        std::vector<std::string> splits;
        bool accepted = false;
        try {
            llama_model_loader loader(nullptr, nullptr, nullptr, "", splits, file.get(),
                    params.load_mode, params.check_tensors, params.no_alloc, params.load_mtp, nullptr, nullptr);
            llama_model_ptr model(llama_model_create(loader, params));
            model->load_hparams(loader);
            accepted = true;
            GGML_ASSERT(model->hparams.dflash_selector_top_k == c.top_k);
        } catch (const std::runtime_error & err) {
            if (std::string(err.what()).find("DFlash2 hidden size is too small for the selector lattice") == std::string::npos) {
                fprintf(stderr, "unexpected metadata error: %s\n", err.what());
                return 1;
            }
        }
        const bool pass = accepted == c.valid;
        printf("DFlash2 selector metadata top_k=%" PRIu32 " selector=%d accepted=%d expected=%d %s\n",
                c.top_k, c.selector, accepted, c.valid, pass ? "OK" : "FAIL");
        ok &= pass;
    }
    return ok ? 0 : 1;
}
#endif

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
#ifdef LLAMA_TEST_MODEL_METADATA
    bool qwen_gdn = false;
    bool indexer_metadata = false;
    bool kpool_metadata = false;
    bool gemma4_ple_metadata = false;
    bool deepseek41_engram_metadata = false;
    bool rwkv_shift_views = false;
    bool dflash2_metadata = false;
    bool t5_bucket_metadata = false;
#endif

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--rpc") == 0) {
            if (i + 1 < argc) {
                // must precede -b so that the RPC devices can be selected by name
                if (!add_rpc_devices(argv[++i])) {
                    return 1;
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
#ifdef LLAMA_TEST_MODEL_METADATA
        } else if (strcmp(argv[i], "--qwen-gdn") == 0) {
            qwen_gdn = true;
        } else if (strcmp(argv[i], "--indexer-metadata") == 0) {
            indexer_metadata = true;
        } else if (strcmp(argv[i], "--rwkv-shift-views") == 0) {
            rwkv_shift_views = true;
        } else if (strcmp(argv[i], "--deepseek41-engram-metadata") == 0) {
            deepseek41_engram_metadata = true;
        } else if (strcmp(argv[i], "--gemma4-ple-metadata") == 0) {
            gemma4_ple_metadata = true;
        } else if (strcmp(argv[i], "--kpool-metadata") == 0) {
            kpool_metadata = true;
        } else if (strcmp(argv[i], "--dflash2-metadata") == 0) {
            dflash2_metadata = true;
        } else if (strcmp(argv[i], "--t5-bucket-metadata") == 0) {
            t5_bucket_metadata = true;
#endif
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
#ifdef LLAMA_TEST_MODEL_METADATA
        if (t5_bucket_metadata) {
            return test_t5_bucket_metadata();
        }
        if (dflash2_metadata) {
            return test_dflash2_metadata();
        }
        if (qwen_gdn) {
            return test_qwen_gdn_metadata(seed, stdev);
        }
        if (indexer_metadata) {
            return test_indexer_metadata(seed, stdev);
        }
        if (rwkv_shift_views) {
            return test_rwkv_shift_views();
        }
        if (deepseek41_engram_metadata) {
            return test_deepseek41_engram_metadata(seed, stdev);
        }
        if (gemma4_ple_metadata) {
            return test_gemma4_ple_metadata(seed, stdev);
        }
        if (kpool_metadata) {
            return test_kpool_metadata(seed, stdev);
        }
#endif
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        const int ret = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
        if (ret == 0 && arch_matches(arch_filter, LLM_ARCH_LLAMA4) && target_backend == nullptr) {
            return test_llama4_rope_pattern(seed, stdev, verbosity);
        }
        return ret;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
