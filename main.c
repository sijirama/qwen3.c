
#define _POSIX_C_SOURCE 200809L
#define PCRE2_CODE_UNIT_WIDTH 8

#include <immintrin.h>
#include <inttypes.h>
#include <locale.h>
#include <math.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <pcre2.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <wchar.h>

#define QWEN3_IM_START 151644
#define QWEN3_IM_END 151645

struct Qwen3Tokenizer {
    char** vocab;  // array of strings
    uint64_t vocab_size;

    char** merges;  // array of strings
    uint64_t merge_count;
};

struct GGUFTensorInfo {
    char* name;
    uint32_t ndim;
    uint64_t shape[4];
    uint32_t type;
    uint64_t offset;
};

struct GGUFHeader {
    char magic[4];
    uint32_t version;
    uint64_t tensor_count;
    uint64_t metadata_kv_count;
};

struct Qwen3Config {
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t context_length;
    uint32_t vocab_size;

    float rope_theta;
    float rms_norm_eps;
};

struct Tensor {
    const void* data;
    int64_t shape[4];
    int ndim;
    int type;
};

struct Qwen3Layer {
    struct Tensor attn_q;
    struct Tensor attn_k;
    struct Tensor attn_v;
    struct Tensor attn_output;

    struct Tensor attn_norm;
    struct Tensor ffn_norm;

    struct Tensor ffn_up;
    struct Tensor ffn_gate;
    struct Tensor ffn_down;

    struct Tensor attn_q_norm;
    struct Tensor attn_k_norm;
};

struct Qwen3Model {
    void* mmap_base;
    size_t mmap_size;

    struct GGUFHeader header;
    struct Qwen3Config config;
    struct Qwen3Layer* layers;

    struct Tensor token_embedding;
    struct Tensor output_norm;
    struct Tensor output;
};

struct BPESymbol {
    size_t start;
    size_t len;
};

struct BPESymbolList {
    struct BPESymbol* items;
    size_t count;
};

struct TokenIDs {
    uint32_t* items;
    size_t count;
};

typedef struct {
    float* keys;    // [capacity, dim]
    float* values;  // [capacity, dim]
    int capacity;   // maximum number of tokens
    int length;     // number of tokens currently stored
    int dim;        // width of each key and value vector
} KVCache;

typedef enum { EMPTY, PREFILL, DECODE, FINISHED } RequestState;

/*
 * this represents the persistent state of a request. it exists from when
 * the request comes into our inference engine until generation is done
 * and we free its resources.
 *
 * each request has its own prompt tokens, generated tokens, kv caches
 * and generation state. regardless of how many forward passes we run,
 * this struct stays in memory and gets updated as we generate more tokens.
 *
 * the prompt string is borrowed, and we use the seq_id to access the
 * request in our request array.
 */

typedef struct {
    uint32_t request_id;
    uint32_t seq_id;

    const char* prompt;
    struct TokenIDs prompt_ids;
    size_t prefill_processed;  // prompt tokens successfully added to the cache

    KVCache* caches;

    uint32_t* generated;
    size_t generated_count;
    size_t max_new_tokens;

    RequestState state;
    uint64_t arrival_order;
} Qwen3Request;

/*
 * this represents a single token that we want to process in the current
 * forward pass. unlike the request struct, it doesn't own any persistent
 * resources.
 *
 * it basically tells qwen3_forward which token we're processing, which
 * sequence it belongs to, its position in that sequence and whether
 * we need to compute logits for it.
 *
 * a request can have multiple batch tokens during prefill, one during
 * decode and none when it's finished.
 *
 * before each forward pass, qwen3_generate constructs an array of these
 * using the information from our request structs.
 */

typedef struct {
    uint32_t token_id;
    uint32_t seq_id;
    size_t position;
    bool needs_logits;
} BatchToken;

/*

We already have Qwen3Request, but that represents a request undergoing
inference, including its KV caches and generated tokens.

A waiting request doesn't need all those resources yet.We already have
Qwen3Request, but that represents a request undergoing inference, including its
KV caches and generated tokens.

A waiting request doesn't need all those resources yet.

 */

typedef struct {
    uint32_t request_id;
    const char* prompt;
    size_t max_new_tokens;
} IncomingRequest;

#define MAX_WAITING_REQUESTS 128
#define MAX_ACTIVE_REQUESTS 4

// total token budget for one forward pass (prefill + decode)
#ifndef MAX_BATCH_TOKENS
#define MAX_BATCH_TOKENS 256
#endif

_Static_assert(MAX_BATCH_TOKENS >= MAX_ACTIVE_REQUESTS,
               "batch budget must fit at least one token per active request");

// circular fifo queue
typedef struct {
    IncomingRequest items[MAX_WAITING_REQUESTS];
    size_t head;
    size_t tail;
    size_t count;
} RequestQueue;

typedef enum {
    SCHED_ROUND_ROBIN,
    SCHED_FCFS,
    SCHED_SHORTEST_PREFILL
} SchedulingPolicy;

typedef struct {
    size_t tokens[MAX_ACTIVE_REQUESTS];
} SchedulePlan;

typedef struct {
    struct Qwen3Model* model;
    struct Qwen3Tokenizer* tokenizer;

    RequestQueue waiting;

    Qwen3Request active[MAX_ACTIVE_REQUESTS];
    size_t active_count;

    BatchToken* batch;
    size_t batch_capacity;
    size_t batch_size;

    float* logits;

    SchedulingPolicy policy;
    uint64_t next_arrival_order;
} Qwen3Engine;

// =======================================================
// WAITING QUEUE
// =======================================================

// push to the request waiting queue
bool request_queue_push(RequestQueue* queue, IncomingRequest request) {
    if(queue->count == MAX_WAITING_REQUESTS)
        return false;

    queue->items[queue->tail] = request;
    queue->tail = (queue->tail + 1) % MAX_WAITING_REQUESTS;
    queue->count++;

    return true;
}

// pop from the head
bool request_queue_pop(RequestQueue* queue, IncomingRequest* request) {
    if(queue->count == 0)
        return false;

    *request = queue->items[queue->head];
    queue->head = (queue->head + 1) % MAX_WAITING_REQUESTS;
    queue->count--;

    return true;
}

// is the queue empty ??
bool request_queue_empty(const RequestQueue* queue) {
    return queue->count == 0;
}

bool qwen3_engine_submit(Qwen3Engine* engine, IncomingRequest request) {
    if(!engine || !request.prompt || request.max_new_tokens == 0)
        return false;

    return request_queue_push(&engine->waiting, request);
}

// =====================================================================================
// KV CACHE
// =====================================================================================

void kv_cache_free(KVCache* cache) {
    if(cache == NULL) {
        return;
    }

    free(cache->keys);
    free(cache->values);
    cache->keys = NULL;
    cache->values = NULL;
    cache->capacity = 0;
    cache->length = 0;
    cache->dim = 0;
}

int kv_cache_init(KVCache* cache, int capacity, int dim) {
    if(cache == NULL || capacity <= 0 || dim <= 0) {
        return -1;
    }

    cache->keys = NULL;
    cache->values = NULL;
    cache->capacity = capacity;
    cache->length = 0;
    cache->dim = dim;

    size_t bytes = (size_t)capacity * (size_t)dim * sizeof(float);
    cache->keys = malloc(bytes);
    cache->values = malloc(bytes);

    if(cache->keys == NULL || cache->values == NULL) {
        kv_cache_free(cache);
        return -1;
    }

    return 0;
}

int kv_cache_append(KVCache* cache,
                    const float* keys,
                    const float* values,
                    int n_tokens) {
    if(cache == NULL || keys == NULL || values == NULL || cache->keys == NULL ||
       cache->values == NULL || cache->length < 0 ||
       cache->length >= cache->capacity) {
        return -1;
    }

    if(n_tokens <= 0 || n_tokens > cache->capacity - cache->length)
        return -1;

    size_t offset = (size_t)cache->length * cache->dim;
    size_t bytes = (size_t)n_tokens * cache->dim * sizeof(float);

    memcpy(cache->keys + offset, keys, bytes);
    memcpy(cache->values + offset, values, bytes);

    cache->length += n_tokens;

    return 0;
}

int kv_cache_get(const KVCache* cache,
                 int token_idx,
                 const float** key,
                 const float** value) {
    if(cache == NULL || key == NULL || value == NULL || cache->keys == NULL ||
       cache->values == NULL || token_idx < 0 || token_idx >= cache->length) {
        return -1;
    }

    size_t offset = (size_t)token_idx * (size_t)cache->dim;
    *key = cache->keys + offset;
    *value = cache->values + offset;

    return 0;
}

/*
Modern C Standard (_Float16)

Introduced formally in the ISO/IEC TS 18661-3 extension and incorporated into
the standard library, you can use the _Float16 type. • Compiler Support:
Supported by GCC and Clang on architectures that natively support it or can
emulate it (such as AArch64/ARM64 and x86 with SSE2 enabled).

https://gcc.gnu.org/onlinedocs/gcc/Half-Precision.html

example:
       _Float16 half_float = 12.34f16; // 'f16' literal suffix

Now suppose you want:
    weight[0][0];
    weight[0][1];
    weight[0][35];

You can still retrieve those logical weights, but you must calculate which
physical block contains them.

For a weight at logical position [row, col]:
    size_t block_index = col / 32;
    size_t within_block = col % 32;

Then:
    block_q8_0 *block = &blocks[row * 32 + block_index];

    float value = fp16_to_fp32(block->scale) *
                  block->qs[within_block];

*/

typedef struct {
    uint16_t scale;  // FP16 scale: 2 bytes
    int8_t qs[32];   // 32 quantized weights
} block_q8_0;

// INFO: got this code from chatgpt
// portable IEEE FP16-to-FP32 decoder

static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x03FFu;
    uint32_t bits;

    if(exp == 0) {
        if(frac == 0) {
            bits = sign;
        } else {
            int32_t e = -14;

            while((frac & 0x0400u) == 0) {
                frac <<= 1;
                e--;
            }

            frac &= 0x03FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if(exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }

    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

// ============================================================
// GGUF MODEL FILE PARSER
// ============================================================

enum GGUF_TYPE {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12
};

void print_tensor_metadata(const struct Tensor* tensor) {
    if(!tensor) {
        printf("Tensor is NULL\n");
        return;
    }

    printf("Tensor metadata:\n");
    printf("  Number of dimensions: %d\n", tensor->ndim);
    printf("  Shape: [");
    for(int i = 0; i < tensor->ndim; i++) {
        printf("%" PRId64, tensor->shape[i]);
        if(i < tensor->ndim - 1) {
            printf(", ");
        }
    }
    printf("]\n");
    printf("  Data type: %d\n", tensor->type);
}

// read exactly n bytes from the file into dst.
static bool gguf_read(FILE* file, void* dst, size_t n) {
    return fread(dst, 1, n, file) == n;
}

static bool gguf_read_u32(FILE* file, uint32_t* value) {
    unsigned char b[4];

    if(!gguf_read(file, b, sizeof(b)))
        return false;

    *value = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) |
             ((uint32_t)b[3] << 24);

    return true;
}

static bool gguf_read_u64(FILE* file, uint64_t* value) {
    unsigned char b[8];

    if(!gguf_read(file, b, sizeof(b)))
        return false;

    *value = 0;

    for(int i = 0; i < 8; i++)
        *value |= (uint64_t)b[i] << (8 * i);

    return true;
}

static bool gguf_read_f32(FILE* file, float* value) {
    uint32_t bits;

    if(!gguf_read_u32(file, &bits))
        return false;

    _Static_assert(sizeof(float) == 4, "GGUF requires 32-bit floats");

    memcpy(value, &bits, sizeof(bits));
    return true;
}

// Read a length-prefixed GGUF string.
// Caller must free(*out).
static bool gguf_read_string(FILE* file, char** out) {
    uint64_t len;

    *out = NULL;

    if(!gguf_read_u64(file, &len))
        return false;

    if(len > SIZE_MAX - 1)
        return false;

    // Prevent absurd allocations from malformed files.
    // Increase this limit if a legitimate metadata string needs it.
    const uint64_t MAX_STRING = 64ULL * 1024 * 1024;

    if(len > MAX_STRING)
        return false;

    char* str = malloc((size_t)len + 1);

    if(!str)
        return false;

    if(!gguf_read(file, str, (size_t)len)) {
        free(str);
        return false;
    }

    str[len] = '\0';

    *out = str;
    return true;
}

// Skip bytes without requiring a seekable stream.
static bool gguf_skip_bytes(FILE* file, uint64_t count) {
    unsigned char buffer[4096];

    while(count > 0) {
        size_t n = count < sizeof(buffer) ? (size_t)count : sizeof(buffer);

        if(!gguf_read(file, buffer, n))
            return false;

        count -= n;
    }

    return true;
}

// Skip a GGUF value, including arrays.
// GGUF v3 arrays have a single element type and cannot
// contain nested arrays.
static bool gguf_skip_value(FILE* file, uint32_t type) {
    uint64_t len;

    switch(type) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:
            return gguf_skip_bytes(file, 1);

        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:
            return gguf_skip_bytes(file, 2);

        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32:
            return gguf_skip_bytes(file, 4);

        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64:
            return gguf_skip_bytes(file, 8);

        case GGUF_TYPE_STRING:
            if(!gguf_read_u64(file, &len))
                return false;

            return gguf_skip_bytes(file, len);

        case GGUF_TYPE_ARRAY: {
            uint32_t element_type;
            uint64_t count;

            if(!gguf_read_u32(file, &element_type))
                return false;

            if(!gguf_read_u64(file, &count))
                return false;

            // Nested arrays are not valid in GGUF v3.
            if(element_type > GGUF_TYPE_FLOAT64 ||
               element_type == GGUF_TYPE_ARRAY)
                return false;

            // Avoid enormous loops on malformed input.
            if(count > 1000000000ULL)
                return false;

            for(uint64_t i = 0; i < count; i++) {
                if(!gguf_skip_value(file, element_type))
                    return false;
            }

            return true;
        }

        default:
            return false;
    }
}

// read a UINT32 metadata value, or reject an unexpected type.
static bool gguf_config_u32(FILE* file, uint32_t type, uint32_t* out) {
    if(type != GGUF_TYPE_UINT32)
        return false;

    return gguf_read_u32(file, out);
}

// read a FLOAT32 metadata value.
static bool gguf_config_f32(FILE* file, uint32_t type, float* out) {
    if(type != GGUF_TYPE_FLOAT32)
        return false;

    return gguf_read_f32(file, out);
}

static bool gguf_read_string_array(FILE* file,
                                   uint32_t type,
                                   char*** out_strings,
                                   uint64_t* out_count) {
    if(type != GGUF_TYPE_ARRAY)
        return false;

    uint32_t element_type;
    uint64_t count;

    if(!gguf_read_u32(file, &element_type) || !gguf_read_u64(file, &count))
        return false;

    if(element_type != GGUF_TYPE_STRING)
        return false;

    if(count > SIZE_MAX / sizeof(char*))
        return false;

    char** strings = calloc((size_t)count, sizeof(*strings));

    if(!strings && count != 0)
        return false;

    for(uint64_t i = 0; i < count; i++) {
        if(!gguf_read_string(file, &strings[i])) {
            for(uint64_t j = 0; j < i; j++)
                free(strings[j]);

            free(strings);
            return false;
        }
    }

    *out_strings = strings;
    *out_count = count;

    return true;
}

bool read_gguf_header(FILE* model, struct GGUFHeader* header) {
    if(model == NULL || header == NULL) {
        return false;
    }

    _Static_assert(sizeof(struct GGUFHeader) == 24,
                   "Unexpected GGUFHeader layout");

    if(fseek(model, 0, SEEK_SET) != 0) {
        return false;
    }

    size_t bytes_read = fread(header, 1, sizeof(struct GGUFHeader), model);

    if(bytes_read != sizeof(struct GGUFHeader)) {
        return false;
    }

    if(memcmp(header->magic, "GGUF", 4) != 0) {
        return false;
    }

    if(header->version != 3) {
        return false;
    }

    return true;
}

// parse metadata and populate the Qwen3 configuration.
// important reading:
// https://github.com/ggml-org/ggml/blob/master/docs/gguf.md?utm_source=chatgpt.com#file-structure
bool read_gguf_metadata(FILE* file,
                        const struct GGUFHeader* header,
                        struct Qwen3Config* config,
                        struct Qwen3Tokenizer* tokenizer) {
    if(!file || !header || !config)
        return false;

    memset(config, 0, sizeof(*config));
    memset(tokenizer, 0, sizeof(*tokenizer));

    for(uint64_t i = 0; i < header->metadata_kv_count; i++) {
        char* key = NULL;
        uint32_t type;
        bool ok = false;

        if(!gguf_read_string(file, &key))
            return false;

        if(!gguf_read_u32(file, &type)) {
            free(key);
            return false;
        }

        if(strcmp(key, "qwen3.block_count") == 0) {
            ok = gguf_config_u32(file, type, &config->num_layers);
        } else if(strcmp(key, "qwen3.embedding_length") == 0) {
            ok = gguf_config_u32(file, type, &config->hidden_size);
        } else if(strcmp(key, "qwen3.feed_forward_length") == 0) {
            ok = gguf_config_u32(file, type, &config->intermediate_size);
        } else if(strcmp(key, "qwen3.attention.head_count") == 0) {
            ok = gguf_config_u32(file, type, &config->num_heads);
        } else if(strcmp(key, "qwen3.attention.head_count_kv") == 0) {
            ok = gguf_config_u32(file, type, &config->num_kv_heads);
        } else if(strcmp(key, "qwen3.attention.key_length") == 0) {
            ok = gguf_config_u32(file, type, &config->head_dim);
        } else if(strcmp(key, "qwen3.context_length") == 0) {
            ok = gguf_config_u32(file, type, &config->context_length);
        } else if(strcmp(key, "qwen3.rope.freq_base") == 0) {
            ok = gguf_config_f32(file, type, &config->rope_theta);
        } else if(strcmp(key, "qwen3.attention.layer_norm_rms_epsilon") == 0) {
            ok = gguf_config_f32(file, type, &config->rms_norm_eps);
        } else if(strcmp(key, "tokenizer.ggml.tokens") == 0) {
            ok = gguf_read_string_array(file,
                                        type,
                                        &tokenizer->vocab,
                                        &tokenizer->vocab_size);
        } else if(strcmp(key, "tokenizer.ggml.merges") == 0) {
            ok = gguf_read_string_array(file,
                                        type,
                                        &tokenizer->merges,
                                        &tokenizer->merge_count);
        } else if(strcmp(key, "tokenizer.ggml.pre") == 0) {
            char* pre_str = NULL;
            if(!gguf_read_string(file, &pre_str)) {
                free(key);
                return false;
            }
            printf("tokenizer.ggml.pre: %s\n", pre_str);
            free(pre_str);
            ok = true;
        } else {
            // Unknown or currently unused metadata.
            ok = gguf_skip_value(file, type);
        }

        free(key);

        if(!ok)
            return false;
    }

    if(tokenizer->vocab_size > UINT32_MAX)
        return false;

    config->vocab_size = (uint32_t)tokenizer->vocab_size;

    // Minimal sanity checks.
    if(config->num_layers == 0 || config->hidden_size == 0 ||
       config->num_heads == 0 || config->num_kv_heads == 0 ||
       config->num_heads % config->num_kv_heads != 0) {
        return false;
    }

    return true;
}

static bool read_gguf_tensor_info(FILE* file, struct GGUFTensorInfo* info) {
    memset(info, 0, sizeof(*info));

    if(!gguf_read_string(file, &info->name))
        return false;

    if(!gguf_read_u32(file, &info->ndim))
        goto fail;

    if(info->ndim == 0 || info->ndim > 4)
        goto fail;

    for(uint32_t i = 0; i < info->ndim; i++) {
        if(!gguf_read_u64(file, &info->shape[i]))
            goto fail;

        if(info->shape[i] == 0)
            goto fail;
    }

    if(!gguf_read_u32(file, &info->type))
        goto fail;

    if(!gguf_read_u64(file, &info->offset))
        goto fail;

    return true;

fail:
    free(info->name);
    info->name = NULL;
    return false;
}

bool read_gguf_tensor_infos(FILE* file,
                            const struct GGUFHeader* header,
                            struct GGUFTensorInfo** out_infos) {
    if(!file || !header || !out_infos)
        return false;

    *out_infos = NULL;

    if(header->tensor_count == 0 ||
       header->tensor_count > SIZE_MAX / sizeof(struct GGUFTensorInfo))
        return false;

    struct GGUFTensorInfo* infos =
        calloc((size_t)header->tensor_count, sizeof(struct GGUFTensorInfo));

    if(!infos)
        return false;

    for(uint64_t i = 0; i < header->tensor_count; i++) {
        if(!read_gguf_tensor_info(file, &infos[i])) {
            for(uint64_t j = 0; j < i; j++)
                free(infos[j].name);

            free(infos);
            return false;
        }
    }

    *out_infos = infos;
    return true;
}

// we used this function to look for some tokens and get their ids
bool qwen3_token_id(const struct Qwen3Tokenizer* tokenizer,
                    const char* token,
                    uint32_t* id) {
    if(!tokenizer || !tokenizer->vocab || !token || !id)
        return false;

    for(size_t i = 0; i < tokenizer->vocab_size; i++) {
        if(tokenizer->vocab[i] && strcmp(tokenizer->vocab[i], token) == 0) {
            *id = (uint32_t)i;
            return true;
        }
    }

    return false;
}

bool qwen3_map_file(const char* path,
                    struct GGUFTensorInfo* infos,
                    uint64_t tensor_data_start,
                    struct Qwen3Model* model) {
    FILE* file = fopen(path, "rb");
    if(!file) {
        return false;
    }

    int fd = fileno(file);
    if(fd == -1) {
        fclose(file);
        return false;
    }

    if(fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return false;
    }

    long file_size = ftell(file);
    if(file_size <= 0) {
        fclose(file);
        return false;
    }

    if(fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return false;
    }

    void* base = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if(base == MAP_FAILED) {
        fclose(file);
        return false;
    }

    model->mmap_base = base;
    model->mmap_size = file_size;

    // Once mmap succeeds, the mapping remains valid after closing the file.
    // The mapping owns the model data from this point onward.
    fclose(file);
    file = NULL;

    // allocate layers array
    model->layers = calloc(model->config.num_layers, sizeof(struct Qwen3Layer));
    if(!model->layers) {
        goto fail_mapped;
    }

    bool found_output_norm = false;
    bool found_token_embedding = false;
    bool found_output = false;

    // The first version of the loader assumed output_norm.weight and
    // token_embd.weight were tensor descriptors 0 and 1. That was true in
    // our test GGUF, but descriptor ordering is not guaranteed by the format,
    // so we now find both tensors by name in the same loop as the layer data.

    for(uint64_t i = 0; i < model->header.tensor_count; i++) {
        char* name = infos[i].name;
        uint64_t offset = infos[i].offset;

        // Validate the tensor start before doing pointer arithmetic. This
        // prevents a malformed GGUF offset from producing a pointer outside
        // the memory-mapped file. Full tensor-size validation comes later.

        if(tensor_data_start > model->mmap_size ||
           offset > model->mmap_size - tensor_data_start) {
            fprintf(stderr,
                    "Tensor '%s' starts outside the mapped file\n",
                    name);
            goto fail_mapped;
        }

        struct Tensor tensor = {.data = (const uint8_t*)model->mmap_base +
                                        tensor_data_start + offset,
                                .ndim = infos[i].ndim,
                                .type = infos[i].type};

        memcpy(tensor.shape, infos[i].shape, sizeof(infos[i].shape));

        if(strcmp(name, "output_norm.weight") == 0) {
            model->output_norm = tensor;
            found_output_norm = true;
            continue;
        }

        if(strcmp(name, "token_embd.weight") == 0) {
            model->token_embedding = tensor;
            found_token_embedding = true;
            continue;
        }

        if(strcmp(name, "output.weight") == 0) {
            model->output = tensor;
            found_output = true;
            continue;
        }

        // simple parsing: find layer index from name
        int layer_idx = -1;
        if(sscanf(name, "blk.%d.", &layer_idx) != 1) {
            // not a layer tensor, skip
            continue;
        }

        if(layer_idx < 0 || (uint32_t)layer_idx >= model->config.num_layers) {
            // invalid layer index, skip
            continue;
        }

        struct Qwen3Layer* layer = &model->layers[layer_idx];

        // map tensor to layer field based on suffix
        if(strstr(name, "attn_q.weight")) {
            layer->attn_q = tensor;
        } else if(strstr(name, "attn_k.weight")) {
            layer->attn_k = tensor;
        } else if(strstr(name, "attn_v.weight")) {
            layer->attn_v = tensor;
        } else if(strstr(name, "attn_output.weight")) {
            layer->attn_output = tensor;
        } else if(strstr(name, "attn_norm.weight")) {
            layer->attn_norm = tensor;
        } else if(strstr(name, "ffn_norm.weight")) {
            layer->ffn_norm = tensor;
        } else if(strstr(name, "ffn_up.weight")) {
            layer->ffn_up = tensor;
        } else if(strstr(name, "ffn_gate.weight")) {
            layer->ffn_gate = tensor;
        } else if(strstr(name, "ffn_down.weight")) {
            layer->ffn_down = tensor;
        } else if(strstr(name, "attn_q_norm.weight")) {
            layer->attn_q_norm = tensor;
        } else if(strstr(name, "attn_k_norm.weight")) {
            layer->attn_k_norm = tensor;
        }
    }

    if(!found_output_norm || !found_token_embedding) {
        fprintf(stderr, "Missing output norm or token embedding tensor\n");
        goto fail_mapped;
    }

    // Qwen3-0.6B uses tied input/output embeddings: this GGUF has no
    // separate output.weight tensor, so the LM head reads token_embd.weight.
    if(!found_output) {
        model->output = model->token_embedding;
        found_output = true;
    }

    for(uint32_t i = 0; i < model->config.num_layers; i++) {
        struct Qwen3Layer* layer = &model->layers[i];

        if(!layer->attn_q.data || !layer->attn_k.data || !layer->attn_v.data ||
           !layer->attn_output.data || !layer->attn_norm.data ||
           !layer->ffn_norm.data || !layer->ffn_up.data ||
           !layer->ffn_gate.data || !layer->ffn_down.data ||
           !layer->attn_q_norm.data || !layer->attn_k_norm.data) {
            fprintf(stderr, "Missing tensor in layer %u\n", i);
            goto fail_mapped;
        }
    }

    return true;

fail_mapped:
    free(model->layers);
    model->layers = NULL;
    munmap(model->mmap_base, model->mmap_size);
    model->mmap_base = NULL;
    model->mmap_size = 0;
    if(file)
        fclose(file);
    return false;
}

// ============================================================
// TOKENIZER
// ============================================================

// In C, char occupies exactly one byte. But one byte is not necessarily one
// complete Unicode character.

// our vocabulary contains the tokenizer's serialized token representations, not
// necessarily the original raw text bytes.

struct Chunk {
    size_t start;
    size_t len;
};

struct ChunkList {
    struct Chunk* items;
    size_t count;
};

// splits text using Qwen2 pre-tokenization rules.
// start and len are UTF-8 byte offsets.
// we use qwen2 pretokenization scheme because that's what qwen3 uses (verified
// from the fileformat) used PCRE2, a C-compatible regex engine that supports
// Unicode properties

static const char* QWEN2_PATTERN =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

/*
 * Splits UTF-8 text into chunks using Qwen2 pre-tokenization rules.
 *
 * The function does not allocate separate strings for each chunk.
 * Instead, it returns byte offsets and lengths into the original text.
 *
 * Example:
 *
 *   Input:
 *       "Hello world! I'm learning C in 2026."
 *
 *   Output chunks:
 *       ["Hello", " world", "!", " I", "'m",
 *        " learning", " C", " in", " ", "2", "0", "2", "6", "."]
 *
 *   Each chunk is represented by:
 *
 *       struct Chunk {
 *           size_t start; // byte offset into original text
 *           size_t len;   // number of bytes in chunk
 *       };
 *
 *   Example:
 *       "Hello"  -> { start: 0,  len: 5 }
 *       " world" -> { start: 5,  len: 6 }
 *       "!"      -> { start: 11, len: 1 }
 *
 *   Usage:
 *       struct ChunkList chunks =
 *           qwen2_pre_tokenize(text, strlen(text));
 *
 *       for (size_t i = 0; i < chunks.count; i++) {
 *           struct Chunk c = chunks.items[i];
 *           printf("%.*s\n", (int)c.len, text + c.start);
 *       }
 *
 *       free(chunks.items);
 *
 *   The returned chunks are processed independently by byte-level BPE.
 */

struct ChunkList qwen2_pre_tokenize(const char* text, size_t text_len) {
    struct ChunkList result = {0};

    if(!text || text_len == 0)
        return result;

    int error;
    PCRE2_SIZE error_offset;

    pcre2_code* regex = pcre2_compile((PCRE2_SPTR)QWEN2_PATTERN,
                                      PCRE2_ZERO_TERMINATED,
                                      PCRE2_UTF | PCRE2_UCP,
                                      &error,
                                      &error_offset,
                                      NULL);

    if(!regex)
        return result;

    pcre2_match_data* match_data =
        pcre2_match_data_create_from_pattern(regex, NULL);

    if(!match_data) {
        pcre2_code_free(regex);
        return result;
    }

    size_t capacity = 16;
    result.items = malloc(capacity * sizeof(struct Chunk));

    if(!result.items)
        goto cleanup;

    PCRE2_SIZE offset = 0;

    while(offset < text_len) {
        int rc = pcre2_match(regex,
                             (PCRE2_SPTR)text,
                             text_len,
                             offset,
                             0,
                             match_data,
                             NULL);

        if(rc < 0)
            goto fail;

        PCRE2_SIZE* ovector = pcre2_get_ovector_pointer(match_data);

        size_t start = ovector[0];
        size_t end = ovector[1];

        // The pattern must consume input continuously.
        if(start != offset || end <= start)
            goto fail;

        if(result.count == capacity) {
            if(capacity > SIZE_MAX / (2 * sizeof(struct Chunk)))
                goto fail;

            capacity *= 2;

            struct Chunk* items =
                realloc(result.items, capacity * sizeof(struct Chunk));

            if(!items)
                goto fail;

            result.items = items;
        }

        result.items[result.count++] =
            (struct Chunk){.start = start, .len = end - start};

        offset = end;
    }

    goto cleanup;

fail:
    free(result.items);
    result = (struct ChunkList){0};

cleanup:
    pcre2_match_data_free(match_data);
    pcre2_code_free(regex);

    return result;
}

/*

mapped = "Ġworld"

Symbol 0: "Ġ"   start=0, len=2
Symbol 1: "w"   start=2, len=1
Symbol 2: "o"   start=3, len=1
Symbol 3: "r"   start=4, len=1
Symbol 4: "l"   start=5, len=1
Symbol 5: "d"   start=6, len=1

*/

struct BPESymbolList bpe_init_symbols(const char* mapped, size_t mapped_len) {
    struct BPESymbolList result = {0};

    // Upper bound: one symbol per byte.
    result.items = malloc(mapped_len * sizeof(struct BPESymbol));

    if(!result.items)
        return result;

    size_t i = 0;

    while(i < mapped_len) {
        unsigned char b = (unsigned char)mapped[i];

        size_t len;

        if(b < 0x80)
            len = 1;
        else if((b & 0xE0) == 0xC0)
            len = 2;
        else if((b & 0xF0) == 0xE0)
            len = 3;
        else if((b & 0xF8) == 0xF0)
            len = 4;
        else
            goto fail;

        if(len > mapped_len - i)
            goto fail;

        for(size_t j = 1; j < len; j++) {
            if(((unsigned char)mapped[i + j] & 0xC0) != 0x80)
                goto fail;
        }

        result.items[result.count++] =
            (struct BPESymbol){.start = i, .len = len};

        i += len;
    }

    return result;

fail:
    free(result.items);
    return (struct BPESymbolList){0};
}

static bool bpe_pair_matches(const char* mapped,
                             struct BPESymbol left,
                             struct BPESymbol right,
                             const char* rule) {
    // A merge rule is "left right".
    const char* separator = strchr(rule, ' ');
    if(!separator)
        return false;

    size_t left_len = (size_t)(separator - rule);
    size_t right_len = strlen(separator + 1);

    return left.len == left_len && right.len == right_len &&
           memcmp(mapped + left.start, rule, left_len) == 0 &&
           memcmp(mapped + right.start, separator + 1, right_len) == 0;
}

bool bpe_apply_merges(struct Qwen3Tokenizer* tokenizer,
                      struct BPESymbolList* symbols,
                      const char* mapped) {
    if(!tokenizer || !symbols || !mapped)
        return false;

    while(symbols->count > 1) {
        size_t best_rank = SIZE_MAX;
        size_t best_index = SIZE_MAX;

        // Examine every adjacent pair.
        for(size_t i = 0; i + 1 < symbols->count; i++) {
            struct BPESymbol left = symbols->items[i];
            struct BPESymbol right = symbols->items[i + 1];

            // Find the merge rule for this pair.
            for(size_t rank = 0; rank < tokenizer->merge_count; rank++) {
                if(rank >= best_rank)
                    break;

                if(bpe_pair_matches(mapped,
                                    left,
                                    right,
                                    tokenizer->merges[rank])) {
                    best_rank = rank;
                    best_index = i;
                    break;
                }
            }
        }

        // No pair can be merged anymore.
        if(best_index == SIZE_MAX)
            break;

        // Merge symbols[best_index] with the next symbol.
        symbols->items[best_index].len += symbols->items[best_index + 1].len;

        // Remove the second symbol by shifting the array left.
        for(size_t j = best_index + 1; j + 1 < symbols->count; j++) {
            symbols->items[j] = symbols->items[j + 1];
        }

        symbols->count--;
    }

    return true;
}

bool bpe_to_token_ids(struct Qwen3Tokenizer* tokenizer,
                      struct BPESymbolList* symbols,
                      const char* mapped,
                      struct TokenIDs* tokenIds) {
    if(!tokenizer || !symbols || !mapped || !tokenIds)
        return false;

    for(size_t i = 0; i < symbols->count; i++) {
        struct BPESymbol symbol = symbols->items[i];

        bool found = false;

        for(size_t id = 0; id < tokenizer->vocab_size; id++) {
            const char* token = tokenizer->vocab[id];

            if(strlen(token) == symbol.len &&
               memcmp(token, mapped + symbol.start, symbol.len) == 0) {
                // Assumes tokenIds->items has sufficient capacity.
                tokenIds->items[tokenIds->count++] = (uint32_t)id;

                found = true;
                break;
            }
        }

        if(!found)
            return false;
    }

    return true;
}

/*


*/

void bytes_to_unicode(uint32_t table[256]) {
    // Step 1: Keep printable bytes unchanged.
    for(int b = 33; b <= 126; b++)
        table[b] = b;

    for(int b = 161; b <= 172; b++)
        table[b] = b;

    for(int b = 174; b <= 255; b++)
        table[b] = b;

    // Step 2: Map all remaining bytes to code points >= 256.
    uint32_t next = 256;

    for(int b = 0; b < 256; b++) {
        bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
                         (b >= 174 && b <= 255);

        if(!printable) {
            table[b] = next++;
        }
    }
}

// icl, chatgpt gave me this code lmao
static int encode_utf8(uint32_t cp, char* out) {
    if(cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }

    out[0] = (char)(0xC0 | (cp >> 6));
    out[1] = (char)(0x80 | (cp & 0x3F));
    return 2;
}

bool qwen3_tokenize(struct Qwen3Tokenizer* tokenizer,
                    struct ChunkList* chunks,
                    struct TokenIDs* tokenIds,
                    const char* text) {
    if(!chunks || !tokenIds || !text)
        return false;

    uint32_t table[256];
    bytes_to_unicode(table);

    // 1. Enable the system's default locale (required for proper UTF-8
    // interpretation)
    setlocale(LC_ALL, "");
    struct Chunk c;

    for(size_t i = 0; i < chunks->count; i++) {
        c = chunks->items[i];

        const unsigned char* bytes = (const unsigned char*)text + c.start;

        char* mapped = malloc(c.len * 2 + 1);
        if(!mapped)
            return false;

        size_t mapped_len = 0;

        for(size_t j = 0; j < c.len; j++) {
            uint8_t b = bytes[j];

            // Original byte -> Unicode code point
            uint32_t cp = table[b];

            // Unicode code point -> UTF-8 bytes
            mapped_len += encode_utf8(cp, mapped + mapped_len);
        }

        mapped[mapped_len] = '\0';

        struct BPESymbolList symbols = bpe_init_symbols(mapped, mapped_len);

        if(!symbols.items && mapped_len != 0) {
            free(mapped);
            return false;
        }

        if(!bpe_apply_merges(tokenizer, &symbols, mapped)) {
            free(symbols.items);
            free(mapped);
            return false;
        }

        if(!bpe_to_token_ids(tokenizer, &symbols, mapped, tokenIds)) {
            free(symbols.items);
            free(mapped);
            return false;
        }

        free(symbols.items);
        free(mapped);
    }

    return true;
}

bool prepare_prompt(struct Qwen3Tokenizer* tokenizer,
                    const char* prompt,
                    struct TokenIDs* output) {
    if(!tokenizer || !prompt || !output)
        return false;

    // Qwen3 chat format:
    // <|im_start|>user\n{prompt}<|im_end|>
    // <|im_start|>assistant\n

    const char* prefix = "user\n";
    const char* suffix = "assistant\n";

    size_t prompt_len = strlen(prompt);
    size_t prefix_len = strlen(prefix);
    size_t suffix_len = strlen(suffix);

    if(prompt_len > SIZE_MAX - prefix_len - suffix_len - 4)
        return false;

    size_t capacity = prefix_len + prompt_len + suffix_len + 4;

    // Temporary text: "user\n{prompt}"
    char* user_text = malloc(prefix_len + prompt_len + 1);
    if(!user_text)
        return false;

    memcpy(user_text, prefix, prefix_len);
    memcpy(user_text + prefix_len, prompt, prompt_len + 1);

    struct TokenIDs result = {0};
    result.items = malloc(capacity * sizeof(uint32_t));

    if(!result.items) {
        free(user_text);
        return false;
    }

    // 1. <|im_start|>
    result.items[result.count++] = QWEN3_IM_START;

    // 2. Tokenize "user\n{prompt}"
    struct ChunkList chunks = qwen2_pre_tokenize(user_text, strlen(user_text));

    if(!qwen3_tokenize(tokenizer, &chunks, &result, user_text)) {
        free(chunks.items);
        goto cleanup;
    }

    free(chunks.items);

    // 3. <|im_end|>
    result.items[result.count++] = QWEN3_IM_END;

    // 4. <|im_start|>
    result.items[result.count++] = QWEN3_IM_START;

    // 5. Tokenize "assistant\n"
    chunks = qwen2_pre_tokenize(suffix, suffix_len);

    if(!qwen3_tokenize(tokenizer, &chunks, &result, suffix)) {
        free(chunks.items);
        goto cleanup;
    }

    free(chunks.items);

    *output = result;
    free(user_text);
    return true;

cleanup:
    free(result.items);
    free(user_text);
    return false;
}

bool qwen3_decode(const struct Qwen3Tokenizer* tokenizer,
                  const uint32_t* token_ids,
                  size_t n_tokens,
                  char* output,
                  size_t output_capacity) {
    if(!tokenizer || !tokenizer->vocab || (!token_ids && n_tokens != 0) ||
       !output || output_capacity == 0)
        return false;

    uint32_t byte_map[256];
    bytes_to_unicode(byte_map);

    size_t out_len = 0;

    for(size_t t = 0; t < n_tokens; t++) {
        uint32_t id = token_ids[t];

        if(id >= tokenizer->vocab_size)
            return false;

        const char* piece = tokenizer->vocab[id];
        if(!piece)
            return false;

        // Special tokens are handled by the generation loop.
        // Don't send their literal strings through this decoder.
        if(piece[0] == '<' && piece[1] == '|')
            continue;

        const unsigned char* p = (const unsigned char*)piece;

        while(*p) {
            uint32_t cp;

            // Decode one UTF-8 code point.
            if(*p < 0x80) {
                cp = *p++;
            } else if((*p & 0xE0) == 0xC0 && p[1] && (p[1] & 0xC0) == 0x80) {
                cp = ((uint32_t)(p[0] & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
                p += 2;
            } else {
                return false;
            }

            // Reverse the byte-to-Unicode mapping.
            bool found = false;

            for(size_t b = 0; b < 256; b++) {
                if(byte_map[b] == cp) {
                    if(out_len >= output_capacity - 1)
                        return false;

                    output[out_len++] = (char)b;
                    found = true;
                    break;
                }
            }

            if(!found)
                return false;
        }
    }

    output[out_len] = '\0';
    return true;
}

// ============================================================
// KERNELS
// ============================================================

inline bool dot(float* a, float* b, float* c, size_t n) {
    float sum = 0.0f;

    for(size_t i = 0; i < n; i++) {
        sum += a[i] * b[i];
    }

    *c = sum;
    return true;
}

inline bool mulvec(float* a, float* b, float* c, size_t n) {
    for(size_t i = 0; i < n; i++) {
        c[i] = a[i] * b[i];
    }
    return true;
}

uint32_t argmax(const float* logits, size_t vocab_size) {
    uint32_t best = 0;

    for(size_t i = 1; i < vocab_size; i++) {
        if(logits[i] > logits[best]) {
            best = (uint32_t)i;
        }
    }

    return best;
}

bool embed_lookup_scalar_FP32(const uint32_t* token_ids,
                              const void* embedding,
                              float* output,
                              size_t n_tokens,
                              size_t hidden_size) {
    for(size_t i = 0; i < n_tokens; i++) {
        uint32_t token_id = token_ids[i];
        float* row_start = (float*)embedding + (token_id * hidden_size);
        memcpy(output + i * hidden_size,
               row_start,
               hidden_size * sizeof(float));
    }

    return true;
}

bool embed_lookup_scalar_Q8_0(const uint32_t* token_ids,
                              const void* embedding,
                              float* output,
                              size_t n_tokens,
                              size_t hidden_size) {
    if(hidden_size % 32 != 0)
        return false;

    // n blocks for q8_0 because there are 32 weights in a block
    size_t n_blocks = hidden_size / 32;

    for(size_t i = 0; i < n_tokens; i++) {
        uint32_t token_id = token_ids[i];
        const block_q8_0* blocks =
            (const block_q8_0*)embedding + token_id * n_blocks;

        for(size_t block_idx = 0; block_idx < n_blocks; block_idx++) {
            const block_q8_0* block = &blocks[block_idx];
            float scale = fp16_to_fp32(block->scale);

            size_t base_idx = i * hidden_size + block_idx * 32;
            size_t limit = (block_idx == n_blocks - 1)
                               ? (hidden_size - block_idx * 32)
                               : 32;

            for(size_t j = 0; j < limit; j++) {
                output[base_idx + j] = scale * (float)block->qs[j];
            }
        }
    }

    return true;
}

bool rmsnorm_scalar(const float* input,
                    const float* gamma,
                    float* output,
                    size_t n_tokens,
                    size_t hidden_size,
                    float eps) {
    if(!input || !gamma || !output || hidden_size == 0)
        return false;

    for(size_t i = 0; i < n_tokens; i++) {
        const float* row = input + i * hidden_size;
        float* out = output + i * hidden_size;

        float sum_sq = 0.0f;

        for(size_t j = 0; j < hidden_size; j++) {
            sum_sq += row[j] * row[j];
        }

        float inv_rms = 1.0f / sqrtf(sum_sq / hidden_size + eps);

        for(size_t j = 0; j < hidden_size; j++) {
            out[j] = row[j] * inv_rms * gamma[j];
        }
    }
    return true;
}

bool rms_norm_heads_inplace(const struct Tensor* weight,
                            float* x,
                            size_t n_tokens,
                            size_t n_heads,
                            size_t head_dim,
                            float eps) {
    if(!weight || !weight->data || !x || head_dim == 0)
        return false;

    const float* gamma = (const float*)weight->data;

    for(size_t t = 0; t < n_tokens; t++) {
        for(size_t h = 0; h < n_heads; h++) {
            float* head = x + (t * n_heads + h) * head_dim;

            float sum_sq = 0.0f;

            for(size_t i = 0; i < head_dim; i++) {
                sum_sq += head[i] * head[i];
            }

            float inv_rms = 1.0f / sqrtf(sum_sq / head_dim + eps);

            for(size_t i = 0; i < head_dim; i++) {
                head[i] = head[i] * inv_rms * gamma[i];
            }
        }
    }

    return true;
}

// ============================================================
// FORWARD
// ============================================================

bool embedding_lookup(const struct Tensor* embedding,
                      const uint32_t* token_ids,
                      size_t n_tokens,
                      size_t hidden_size,
                      float* output) {
    if(!token_ids || !embedding || !embedding->data || !output ||
       n_tokens == 0 || hidden_size == 0 || embedding->ndim != 2 ||
       embedding->shape[0] != (int64_t)hidden_size ||
       embedding->shape[1] <= 0) {
        return false;
    }

    // GGUF stores this matrix as [hidden_size, vocab_size], while each
    // lookup row is laid out as hidden_size values for one token.
    for(size_t i = 0; i < n_tokens; i++) {
        if((uint64_t)token_ids[i] >= (uint64_t)embedding->shape[1])
            return false;
    }

    switch(embedding->type) {
        case 0:
            return embed_lookup_scalar_FP32(token_ids,
                                            embedding->data,
                                            output,
                                            n_tokens,
                                            hidden_size);
        case 8:
            return embed_lookup_scalar_Q8_0(token_ids,
                                            embedding->data,
                                            output,
                                            n_tokens,
                                            hidden_size);
        default:
            return false;
    }
}

bool rms_norm(const struct Tensor* gamma,
              const float* input,
              float* output,
              size_t n_tokens,
              size_t hidden_size,
              float eps) {
    // input  is [n_tokens, hidden_size]
    // gamaa is            [hidden_size]
    // output is [n_tokens, hidden_size]

    if(!gamma || !gamma->data || !input || !output || gamma->type != 0 ||
       gamma->ndim != 1 || gamma->shape[0] != (int64_t)hidden_size)
        return false;

    return rmsnorm_scalar(input,
                          gamma->data,
                          output,
                          n_tokens,
                          hidden_size,
                          eps);
}

static void rope_rotate_head(float* head,
                             size_t head_dim,
                             size_t position,
                             float rope_theta) {
    const size_t half = head_dim / 2;

    for(size_t i = 0; i < half; i++) {
        float freq = powf(rope_theta, -2.0f * (float)i / (float)head_dim);

        float angle = (float)position * freq;
        float c = cosf(angle);
        float s = sinf(angle);

        float x0 = head[i];
        float x1 = head[i + half];

        head[i] = x0 * c - x1 * s;
        head[i + half] = x0 * s + x1 * c;
    }
}

void softmax_inplace(float* scores, size_t n) {
    float max_val = scores[0];

    for(size_t i = 1; i < n; i++) {
        if(scores[i] > max_val)
            max_val = scores[i];
    }

    float sum = 0.0f;

    for(size_t i = 0; i < n; i++) {
        scores[i] = expf(scores[i] - max_val);
        sum += scores[i];
    }

    for(size_t i = 0; i < n; i++) {
        scores[i] /= sum;
    }
}

bool rope_inplace(float* x,
                  size_t n_tokens,
                  size_t n_heads,
                  size_t head_dim,
                  size_t start_pos,
                  float rope_theta) {
    if(!x || head_dim == 0 || head_dim % 2 != 0 || !isfinite(rope_theta) ||
       rope_theta <= 0.0f)
        return false;

    for(size_t t = 0; t < n_tokens; t++) {
        size_t position = start_pos + t;

        if(position < start_pos)
            return false;

        for(size_t h = 0; h < n_heads; h++) {
            float* head = x + (t * n_heads + h) * head_dim;

            rope_rotate_head(head, head_dim, position, rope_theta);
        }
    }

    return true;
}

static inline float get_q8_0_weight(const block_q8_0* blocks,
                                    size_t blocks_per_row,
                                    size_t o,
                                    size_t i) {
    size_t row_start = o * blocks_per_row;
    size_t block_idx = row_start + i / 32;
    size_t offset = i % 32;

    const block_q8_0* block = &blocks[block_idx];

    float scale = fp16_to_fp32(block->scale);

    return scale * (float)block->qs[offset];
}

bool linear_q8_0_scalar(const struct Tensor* weight,
                        const float* input,
                        float* output,
                        size_t n_tokens,
                        size_t in_features,
                        size_t out_features) {
    if(!weight || !weight->data || !input || !output)
        return false;

    if(in_features == 0 || in_features % 32 != 0)
        return false;

    const block_q8_0* blocks = (const block_q8_0*)weight->data;
    size_t blocks_per_row = in_features / 32;

    for(size_t t = 0; t < n_tokens; t++) {
        for(size_t o = 0; o < out_features; o++) {
            float sum = 0.0f;

            for(size_t i = 0; i < in_features; i++) {
                float x = input[t * in_features + i];
                float w = get_q8_0_weight(blocks, blocks_per_row, o, i);

                sum += x * w;
            }

            output[t * out_features + o] = sum;
        }
    }

    return true;
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float horizontal_sum_avx2(__m256 value) {
    __m128 low = _mm256_castps256_ps128(value);
    __m128 high = _mm256_extractf128_ps(value, 1);

    __m128 sum = _mm_add_ps(low, high);

    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);

    return _mm_cvtss_f32(sum);
}

static inline float dot_q8_0_avx2(const float* input,
                                  const block_q8_0* blocks,
                                  size_t blocks_per_row) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for(size_t b = 0; b < blocks_per_row; b++) {
        const block_q8_0* block = &blocks[b];
        const float* x = input + b * 32;

        float scale = fp16_to_fp32(block->scale);
        __m256 scale_vec = _mm256_set1_ps(scale);

        __m256i q = _mm256_loadu_si256((const __m256i*)block->qs);

        __m128i q_low = _mm256_castsi256_si128(q);
        __m128i q_high = _mm256_extracti128_si256(q, 1);

        __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_low));
        __m256 w1 =
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_low, 8)));
        __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q_high));
        __m256 w3 =
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q_high, 8)));

        w0 = _mm256_mul_ps(w0, scale_vec);
        w1 = _mm256_mul_ps(w1, scale_vec);
        w2 = _mm256_mul_ps(w2, scale_vec);
        w3 = _mm256_mul_ps(w3, scale_vec);

        __m256 x0 = _mm256_loadu_ps(x);
        __m256 x1 = _mm256_loadu_ps(x + 8);
        __m256 x2 = _mm256_loadu_ps(x + 16);
        __m256 x3 = _mm256_loadu_ps(x + 24);

        acc0 = _mm256_fmadd_ps(x0, w0, acc0);
        acc1 = _mm256_fmadd_ps(x1, w1, acc1);
        acc2 = _mm256_fmadd_ps(x2, w2, acc2);
        acc3 = _mm256_fmadd_ps(x3, w3, acc3);
    }

    __m256 sum01 = _mm256_add_ps(acc0, acc1);
    __m256 sum23 = _mm256_add_ps(acc2, acc3);
    __m256 sum = _mm256_add_ps(sum01, sum23);

    return horizontal_sum_avx2(sum);
}

static bool linear_q8_0_avx2(const struct Tensor* weight,
                             const float* input,
                             float* output,
                             size_t n_tokens,
                             size_t in_features,
                             size_t out_features) {
    if(!weight || !weight->data || !input || !output)
        return false;

    if(in_features == 0 || in_features % 32 != 0)
        return false;

    const block_q8_0* blocks = (const block_q8_0*)weight->data;
    const size_t blocks_per_row = in_features / 32;

#pragma omp parallel for collapse(2) schedule(static)
    for(size_t t = 0; t < n_tokens; t++) {
        for(size_t o = 0; o < out_features; o++) {
            const float* x = input + t * in_features;
            const block_q8_0* row = blocks + o * blocks_per_row;

            output[t * out_features + o] =
                dot_q8_0_avx2(x, row, blocks_per_row);
        }
    }
    return true;
}
#endif

bool linear_q8_0(const struct Tensor* weight,
                 const float* input,
                 float* output,
                 size_t n_tokens,
                 size_t in_features,
                 size_t out_features) {
#if defined(__AVX2__) && defined(__FMA__)
    return linear_q8_0_avx2(weight,
                            input,
                            output,
                            n_tokens,
                            in_features,
                            out_features);
#else
    return linear_q8_0_scalar(weight,
                              input,
                              output,
                              n_tokens,
                              in_features,
                              out_features);
#endif
}

// Q=XW_Q+b_Q
// initial implementation can decode the quantized weights
// and multiply them against F32 activations.

bool linear(const struct Tensor* weight,
            const float* input,
            float* output,
            size_t n_tokens,
            size_t in_features,
            size_t out_features) {
    switch(weight->type) {
        case 8:
            return linear_q8_0(weight,
                               input,
                               output,
                               n_tokens,
                               in_features,
                               out_features);
        default:
            return false;
    }
}

void residual_add(float* hidden, const float* scratch, size_t num_values) {
    for(size_t i = 0; i < num_values; i++) {
        hidden[i] += scratch[i];
    }
}

bool mlp(const struct Qwen3Layer* layer,
         const struct Qwen3Config* config,
         const float* input,
         float* output,
         size_t n_tokens) {
    if(!layer || !config || !input || !output || n_tokens == 0)
        return false;

    const size_t hidden_size = config->hidden_size;
    const size_t intermediate_size = config->intermediate_size;

    if(hidden_size == 0 || intermediate_size == 0 ||
       n_tokens > SIZE_MAX / intermediate_size ||
       n_tokens * intermediate_size > SIZE_MAX / sizeof(float))
        return false;

    const size_t num_values = n_tokens * intermediate_size;

    bool success = false;

    // Both buffers have shape [n_tokens, intermediate_size].
    float* gate = malloc(num_values * sizeof(float));
    float* up = malloc(num_values * sizeof(float));

    if(!gate || !up)
        goto cleanup;

    // 1. Gate projection
    // [n_tokens, hidden_size] -> [n_tokens, intermediate_size]
    if(!linear_q8_0(&layer->ffn_gate,
                    input,
                    gate,
                    n_tokens,
                    hidden_size,
                    intermediate_size))
        goto cleanup;

    // 2. Up projection
    // [n_tokens, hidden_size] -> [n_tokens, intermediate_size]
    if(!linear_q8_0(&layer->ffn_up,
                    input,
                    up,
                    n_tokens,
                    hidden_size,
                    intermediate_size))
        goto cleanup;

    // 3. SwiGLU activation
    // gate = SiLU(gate) * up
    for(size_t i = 0; i < num_values; i++) {
        float x = gate[i];

        float silu = x / (1.0f + expf(-x));

        gate[i] = silu * up[i];
    }

    // 4. Down projection
    // [n_tokens, intermediate_size] -> [n_tokens, hidden_size]
    if(!linear_q8_0(&layer->ffn_down,
                    gate,
                    output,
                    n_tokens,
                    intermediate_size,
                    hidden_size))
        goto cleanup;

    success = true;

cleanup:
    free(gate);
    free(up);

    return success;
}

#if defined(__AVX2__) && defined(__FMA__)

static inline float attention_dot_qk_avx2(const float* q,
                                          const float* k,
                                          size_t head_dim) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    size_t d = 0;

    for(; d + 32 <= head_dim; d += 32) {
        __m256 q0 = _mm256_loadu_ps(q + d);
        __m256 q1 = _mm256_loadu_ps(q + d + 8);
        __m256 q2 = _mm256_loadu_ps(q + d + 16);
        __m256 q3 = _mm256_loadu_ps(q + d + 24);

        __m256 k0 = _mm256_loadu_ps(k + d);
        __m256 k1 = _mm256_loadu_ps(k + d + 8);
        __m256 k2 = _mm256_loadu_ps(k + d + 16);
        __m256 k3 = _mm256_loadu_ps(k + d + 24);

        acc0 = _mm256_fmadd_ps(q0, k0, acc0);
        acc1 = _mm256_fmadd_ps(q1, k1, acc1);
        acc2 = _mm256_fmadd_ps(q2, k2, acc2);
        acc3 = _mm256_fmadd_ps(q3, k3, acc3);
    }

    // Remaining complete vectors.
    for(; d + 8 <= head_dim; d += 8) {
        __m256 qv = _mm256_loadu_ps(q + d);
        __m256 kv = _mm256_loadu_ps(k + d);

        acc0 = _mm256_fmadd_ps(qv, kv, acc0);
    }

    // Combine accumulators.
    __m256 acc =
        _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));

    // Horizontal reduction.
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);

    __m128 sum128 = _mm_add_ps(lo, hi);

    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);

    float sum = _mm_cvtss_f32(sum128);

    // Scalar remainder.
    for(; d < head_dim; d++) {
        sum += q[d] * k[d];
    }

    return sum;
}

static inline void attention_weighted_v_avx2(const float* values,
                                             const float* scores,
                                             float* output,
                                             size_t seq_len,
                                             size_t num_kv_heads,
                                             size_t kv_h,
                                             size_t head_dim) {
    const size_t kv_stride = num_kv_heads * head_dim;

    // Initialize output accumulators.
    for(size_t d = 0; d < head_dim; d++) {
        output[d] = 0.0f;
    }

    for(size_t j = 0; j < seq_len; j++) {
        const float* v_head = values + j * kv_stride + kv_h * head_dim;

        // Broadcast one attention score into eight lanes.
        __m256 score_vec = _mm256_set1_ps(scores[j]);

        size_t d = 0;

        for(; d + 8 <= head_dim; d += 8) {
            __m256 v = _mm256_loadu_ps(v_head + d);

            __m256 acc = _mm256_loadu_ps(output + d);

            acc = _mm256_fmadd_ps(score_vec, v, acc);

            _mm256_storeu_ps(output + d, acc);
        }

        // Handle dimensions not divisible by eight.
        for(; d < head_dim; d++) {
            output[d] += scores[j] * v_head[d];
        }
    }
}
#endif

bool attention(const struct Qwen3Layer* layer,
               const struct Qwen3Config* config,
               Qwen3Request* requests,
               size_t num_requests,
               const BatchToken* batch,
               const float* input,
               float* output,
               size_t n_tokens,
               size_t layer_index) {
    if(!layer || !config || !requests || num_requests == 0 || !batch ||
       !input || !output || n_tokens == 0 || layer_index >= config->num_layers)
        return false;

    const size_t num_heads = config->num_heads;
    const size_t num_kv_heads = config->num_kv_heads;
    const size_t head_dim = config->head_dim;
    const size_t hidden_size = config->hidden_size;

    if(num_heads == 0 || num_kv_heads == 0 || head_dim == 0 ||
       hidden_size == 0 || num_heads % num_kv_heads != 0)
        return false;

    const size_t group_size = num_heads / num_kv_heads;

    if(num_heads > SIZE_MAX / head_dim || num_kv_heads > SIZE_MAX / head_dim)
        return false;

    const size_t q_dim = num_heads * head_dim;
    const size_t kv_dim = num_kv_heads * head_dim;

    if(n_tokens > SIZE_MAX / q_dim || n_tokens > SIZE_MAX / kv_dim)
        return false;

    const size_t q_count = n_tokens * q_dim;
    const size_t kv_count = n_tokens * kv_dim;

    if(q_count > SIZE_MAX / sizeof(float) ||
       kv_count > SIZE_MAX / sizeof(float) ||
       num_requests > SIZE_MAX / sizeof(size_t))
        return false;

    bool success = false;

    float* q = NULL;
    float* k = NULL;
    float* v = NULL;
    float* scores = NULL;
    float* attn_out = NULL;

    size_t* new_lengths = NULL;
    size_t max_seq_len = 0;

    // --------------------------------------------------
    // 1. validate caches and calculate new sequence lengths
    // --------------------------------------------------

    new_lengths = calloc(num_requests, sizeof(size_t));

    if(!new_lengths)
        goto cleanup;

    // initialize the expected length of each request's cache

    for(size_t i = 0; i < num_requests; i++) {
        if(requests[i].state == EMPTY)
            continue;

        if(requests[i].seq_id != i || !requests[i].caches)
            goto cleanup;

        KVCache* cache = &requests[i].caches[layer_index];

        if(!cache->keys || !cache->values || cache->capacity <= 0 ||
           cache->length < 0 || cache->length > cache->capacity ||
           cache->dim <= 0 || (size_t)cache->dim != kv_dim)
            goto cleanup;

        new_lengths[i] = (size_t)cache->length;
    }

    // validate that each token belongs to a valid sequence
    // and is being appended at the correct cache position

    for(size_t t = 0; t < n_tokens; t++) {
        const size_t seq_id = batch[t].seq_id;
        const size_t position = batch[t].position;

        if(seq_id >= num_requests)
            goto cleanup;

        if(requests[seq_id].state != PREFILL &&
           requests[seq_id].state != DECODE)
            goto cleanup;

        KVCache* cache = &requests[seq_id].caches[layer_index];

        if(position != new_lengths[seq_id] ||
           position >= (size_t)cache->capacity)
            goto cleanup;

        new_lengths[seq_id]++;

        // find the longest context any query will attend to

        if(new_lengths[seq_id] > max_seq_len)
            max_seq_len = new_lengths[seq_id];
    }

    if(max_seq_len > SIZE_MAX / sizeof(float))
        goto cleanup;

    // --------------------------------------------------
    // 2. allocate temporary attention buffers
    // --------------------------------------------------

    // q: [n_tokens, num_heads, head_dim]
    // k: [n_tokens, num_kv_heads, head_dim]
    // v: [n_tokens, num_kv_heads, head_dim]

    q = malloc(q_count * sizeof(float));
    k = malloc(kv_count * sizeof(float));
    v = malloc(kv_count * sizeof(float));

    // reusable scores buffer large enough for the longest
    // sequence being processed in this batch

    scores = malloc(max_seq_len * sizeof(float));

    // concatenated attention output: [n_tokens, q_dim]

    attn_out = malloc(q_count * sizeof(float));

    if(!q || !k || !v || !scores || !attn_out)
        goto cleanup;

    // --------------------------------------------------
    // 3. batched q, k and v projections
    // --------------------------------------------------

    if(!linear_q8_0(&layer->attn_q, input, q, n_tokens, hidden_size, q_dim))
        goto cleanup;

    if(!linear_q8_0(&layer->attn_k, input, k, n_tokens, hidden_size, kv_dim))
        goto cleanup;

    if(!linear_q8_0(&layer->attn_v, input, v, n_tokens, hidden_size, kv_dim))
        goto cleanup;

    // --------------------------------------------------
    // 4. normalize q and k independently per head
    // --------------------------------------------------

    if(!rms_norm_heads_inplace(&layer->attn_q_norm,
                               q,
                               n_tokens,
                               num_heads,
                               head_dim,
                               config->rms_norm_eps))
        goto cleanup;

    if(!rms_norm_heads_inplace(&layer->attn_k_norm,
                               k,
                               n_tokens,
                               num_kv_heads,
                               head_dim,
                               config->rms_norm_eps))
        goto cleanup;

    // --------------------------------------------------
    // 5. apply rope using each token's sequence position
    // --------------------------------------------------

    // tokens in the batch may belong to different sequences,
    // so their positions are no longer relative to one past_len

    for(size_t t = 0; t < n_tokens; t++) {
        const size_t position = batch[t].position;

        float* q_token = q + t * q_dim;
        float* k_token = k + t * kv_dim;

        if(!rope_inplace(q_token,
                         1,
                         num_heads,
                         head_dim,
                         position,
                         config->rope_theta))
            goto cleanup;

        if(!rope_inplace(k_token,
                         1,
                         num_kv_heads,
                         head_dim,
                         position,
                         config->rope_theta))
            goto cleanup;
    }

    // --------------------------------------------------
    // 6. distribute k and v into their respective caches
    // --------------------------------------------------

    // we can no longer project directly into one cache since
    // the tokens in our batch belong to different sequences

    for(size_t t = 0; t < n_tokens; t++) {
        const size_t seq_id = batch[t].seq_id;
        const size_t position = batch[t].position;

        KVCache* cache = &requests[seq_id].caches[layer_index];

        memcpy(cache->keys + position * kv_dim,
               k + t * kv_dim,
               kv_dim * sizeof(float));

        memcpy(cache->values + position * kv_dim,
               v + t * kv_dim,
               kv_dim * sizeof(float));
    }

    // --------------------------------------------------
    // 7. scaled dot-product attention with gqa
    // --------------------------------------------------

    const float scale = 1.0f / sqrtf((float)head_dim);

    for(size_t t = 0; t < n_tokens; t++) {
        // retrieve the cache belonging to this query's sequence

        const size_t seq_id = batch[t].seq_id;
        const size_t position = batch[t].position;

        KVCache* cache = &requests[seq_id].caches[layer_index];

        // causal attention allows this token to attend to
        // every token in its sequence up to and including itself

        const size_t seq_len = position + 1;

        for(size_t h = 0; h < num_heads; h++) {
            // multiple query heads share one kv head

            const size_t kv_h = h / group_size;

            const float* q_head = q + (t * num_heads + h) * head_dim;

            // ------------------------------------------
            // 7a. calculate attention scores: qk^t
            // ------------------------------------------

            // only attend to keys from the current sequence

            for(size_t j = 0; j < seq_len; j++) {
                const float* k_head =
                    cache->keys + (j * num_kv_heads + kv_h) * head_dim;

                float sum = 0.0f;

#if defined(__AVX2__) && defined(__FMA__)
                sum = attention_dot_qk_avx2(q_head, k_head, head_dim);
#else
                for(size_t d = 0; d < head_dim; d++) {
                    sum += q_head[d] * k_head[d];
                }
#endif

                scores[j] = sum * scale;
            }

            // ------------------------------------------
            // 7b. softmax over allowed key tokens
            // ------------------------------------------

            softmax_inplace(scores, seq_len);

            // ------------------------------------------
            // 7c. weighted sum of v vectors
            // ------------------------------------------

            float* head_output = attn_out + (t * num_heads + h) * head_dim;

#if defined(__AVX2__) && defined(__FMA__)
            attention_weighted_v_avx2(cache->values,
                                      scores,
                                      head_output,
                                      seq_len,
                                      num_kv_heads,
                                      kv_h,
                                      head_dim);
#else

            for(size_t d = 0; d < head_dim; d++) {
                head_output[d] = 0.0f;
            }

            for(size_t j = 0; j < seq_len; j++) {
                const float* v_head =
                    cache->values + (j * num_kv_heads + kv_h) * head_dim;

                const float score = scores[j];

                for(size_t d = 0; d < head_dim; d++) {
                    head_output[d] += score * v_head[d];
                }
            }
#endif
        }
    }

    // --------------------------------------------------
    // 8. batched attention output projection
    // --------------------------------------------------

    // attn_out: [n_tokens, q_dim]
    // output:   [n_tokens, hidden_size]

    if(!linear_q8_0(&layer->attn_output,
                    attn_out,
                    output,
                    n_tokens,
                    q_dim,
                    hidden_size))
        goto cleanup;

    // --------------------------------------------------
    // 9. commit the new cache lengths
    // --------------------------------------------------

    // only update the cache lengths after the entire
    // attention operation has completed successfully

    for(size_t i = 0; i < num_requests; i++) {
        if(requests[i].state == EMPTY)
            continue;

        KVCache* cache = &requests[i].caches[layer_index];
        cache->length = (int)new_lengths[i];
    }

    success = true;

cleanup:
    free(q);
    free(k);
    free(v);
    free(scores);
    free(attn_out);
    free(new_lengths);

    return success;
}

/*
qwen3_forward()
    |
    ├── embedding_lookup()
    |
    ├── for each transformer layer
    |      |
    |      ├── rms_norm()
    |      |      └── rmsnorm_avx2()
    |      |
    |      ├── matmul()
    |      |      └── matmul_avx2()
    |      |
    |      ├── attention()
    |      |
    |      └── ...
    |
    ├── rms_norm()
    |
    └── lm_head()
*/

// logits - n_tokens * model->config.vocab_size * sizeof(float)

/*

old qwen_forward funciton signature
bool qwen3_forward(struct Qwen3Model* model,
                   KVCache* caches,
                   const uint32_t* token_ids,
                   size_t n_tokens,
                   float* logits) {

## new signature summary

We're passing both the requests and the batch because they serve different
purposes.
- requests gives forward access to the persistent KV caches.
- num_requests is the total number of requests.
- batch tells forward which tokens to process, their sequence IDs, positions and
whether they need logits.
- n_tokens is the number of tokens we're processing in this particular forward
pass.
- logits is the output buffer that forward writes into.

*/

bool qwen3_forward(struct Qwen3Model* model,
                   Qwen3Request* requests,
                   size_t num_requests,
                   const BatchToken* batch,
                   size_t n_tokens,
                   float* logits) {
    if(!model || !requests || num_requests == 0 || !batch || !logits ||
       n_tokens == 0)
        return false;

    const size_t hidden_size = model->config.hidden_size;
    const size_t num_layers = model->config.num_layers;
    const size_t vocab_size = model->config.vocab_size;

    if(hidden_size == 0 || num_layers == 0 || vocab_size == 0)
        return false;

    if(n_tokens > SIZE_MAX / hidden_size ||
       n_tokens * hidden_size > SIZE_MAX / sizeof(float))
        return false;

    const size_t num_values = n_tokens * hidden_size;

    float* hidden = NULL;
    float* normed = NULL;
    float* scratch = NULL;
    uint32_t* token_ids = NULL;

    hidden = malloc(num_values * sizeof(float));
    normed = malloc(num_values * sizeof(float));
    scratch = malloc(num_values * sizeof(float));

    if(!hidden || !normed || !scratch)
        goto cleanup;

    // 1. Embedding lookup: token IDs -> F32 hidden states.
    // extract token ids from the batch into a contiguous array

    token_ids = malloc(n_tokens * sizeof(uint32_t));

    if(!token_ids)
        goto cleanup;

    for(size_t i = 0; i < n_tokens; i++) {
        token_ids[i] = batch[i].token_id;
    }

    // retrieve the embeddings for all tokens in the batch

    // [S,1] -> [S, E_DIM]
    if(!embedding_lookup(&model->token_embedding,
                         token_ids,
                         n_tokens,
                         hidden_size,
                         hidden))
        goto cleanup;

    float rms_norm_eps = model->config.rms_norm_eps;

    // 2. all attention layers ran
    for(size_t i = 0; i < model->config.num_layers; i++) {
        struct Qwen3Layer* layer = &model->layers[i];

        // 1. Attention normalization
        // [S, E_DIM]
        if(!rms_norm(&layer->attn_norm,
                     hidden,
                     normed,
                     n_tokens,
                     hidden_size,
                     rms_norm_eps))
            goto cleanup;

        // 2. attention
        if(!attention(layer,
                      &model->config,
                      requests,
                      num_requests,
                      batch,
                      normed,
                      scratch,
                      n_tokens,
                      i))
            goto cleanup;

        // 3. Attention residual
        residual_add(hidden, scratch, num_values);

        // 4. MLP normalization
        if(!rms_norm(&layer->ffn_norm,
                     hidden,
                     normed,
                     n_tokens,
                     hidden_size,
                     rms_norm_eps))
            goto cleanup;

        // 5. MLP
        if(!mlp(layer, &model->config, normed, scratch, n_tokens))
            goto cleanup;

        // 6. MLP residual
        residual_add(hidden, scratch, num_values);
    }

    // Final RMSNorm
    if(!rms_norm(&model->output_norm,
                 hidden,
                 normed,
                 n_tokens,
                 hidden_size,
                 rms_norm_eps))
        goto cleanup;

    // Compute logits only for batch entries that requested them. During
    // prefill this is the last prompt token for each request; during decode it
    // is the single token being processed for that request.
    for(size_t t = 0; t < n_tokens; t++) {
        if(!batch[t].needs_logits)
            continue;

        if(batch[t].seq_id >= num_requests)
            goto cleanup;

        const float* token_hidden = normed + t * hidden_size;
        float* request_logits = logits + batch[t].seq_id * vocab_size;

        if(!linear_q8_0(&model->output,
                        token_hidden,
                        request_logits,
                        1,
                        hidden_size,
                        vocab_size))
            goto cleanup;
    }

    free(hidden);
    free(normed);
    free(scratch);
    free(token_ids);
    return true;

cleanup:
    free(hidden);
    free(normed);
    free(scratch);
    free(token_ids);
    return false;
}

// ============================================================
// PROGRAM CONTROLS
// ============================================================

void destroy_model(struct Qwen3Model* model) {
    if(!model)
        return;

    free(model->layers);
    model->layers = NULL;

    if(model->mmap_base) {
        munmap(model->mmap_base, model->mmap_size);
        model->mmap_base = NULL;
        model->mmap_size = 0;
    }
}

void destroy_tokenizer(struct Qwen3Tokenizer* tokenizer) {
    if(!tokenizer)
        return;

    for(uint64_t i = 0; i < tokenizer->vocab_size; i++)
        free(tokenizer->vocab[i]);

    for(uint64_t i = 0; i < tokenizer->merge_count; i++)
        free(tokenizer->merges[i]);

    free(tokenizer->vocab);
    free(tokenizer->merges);
    memset(tokenizer, 0, sizeof(*tokenizer));
}

struct Qwen3Model* prepare_model(const char* path,
                                 struct Qwen3Tokenizer* tokenizer) {
    if(!path || !tokenizer)
        return NULL;

    memset(tokenizer, 0, sizeof(*tokenizer));

    FILE* file = fopen(path, "rb");
    if(!file)
        return NULL;

    struct GGUFHeader header = {0};
    struct Qwen3Config config = {0};
    struct GGUFTensorInfo* infos = NULL;
    struct Qwen3Model* model = NULL;

    if(!read_gguf_header(file, &header) ||
       !read_gguf_metadata(file, &header, &config, tokenizer) ||
       !read_gguf_tensor_infos(file, &header, &infos))
        goto cleanup;

    long position = ftell(file);
    if(position < 0)
        goto cleanup;

    uint64_t offset = (uint64_t)position;
    uint64_t alignment = 32;
    uint64_t tensor_data_start =
        offset + (alignment - (offset % alignment)) % alignment;

    model = calloc(1, sizeof(*model));
    if(!model)
        goto cleanup;

    model->header = header;
    model->config = config;

    if(!qwen3_map_file(path, infos, tensor_data_start, model))
        goto cleanup;

    for(uint64_t i = 0; i < header.tensor_count; i++)
        free(infos[i].name);
    free(infos);
    fclose(file);
    return model;

cleanup:
    if(infos) {
        for(uint64_t i = 0; i < header.tensor_count; i++)
            free(infos[i].name);
        free(infos);
    }
    fclose(file);
    destroy_model(model);
    free(model);
    destroy_tokenizer(tokenizer);
    return NULL;
}

/*
 * prepares a request before we start generation.
 *
 * we tokenize the prompt, allocate the kv caches for each
 * layer and allocate the buffer for the generated tokens.
 *
 * each request owns these resources independently.
 * if anything fails, we leave cleanup to qwen3_request_free.
 */

bool qwen3_request_init(struct Qwen3Model* model,
                        struct Qwen3Tokenizer* tokenizer,
                        Qwen3Request* request) {
    if(!model || !tokenizer || !request || !request->prompt ||
       request->max_new_tokens == 0)
        return false;

    const size_t num_layers = model->config.num_layers;

    if(num_layers == 0)
        return false;

    // tokenize the request's prompt

    if(!prepare_prompt(tokenizer, request->prompt, &request->prompt_ids))
        return false;

    if(request->prompt_ids.count == 0)
        return false;

    // calculate how much space we need in the kv cache

    if(request->max_new_tokens - 1 > SIZE_MAX - request->prompt_ids.count)
        return false;

    size_t required_capacity =
        request->prompt_ids.count + request->max_new_tokens - 1;

    size_t kv_dim =
        (size_t)model->config.num_kv_heads * (size_t)model->config.head_dim;

    if(kv_dim == 0 || kv_dim > INT32_MAX || required_capacity > INT32_MAX)
        return false;

    // allocate the request's layer-specific kv caches

    request->caches = calloc(num_layers, sizeof(KVCache));

    if(!request->caches)
        return false;

    for(size_t i = 0; i < num_layers; i++) {
        if(kv_cache_init(&request->caches[i],
                         (int)required_capacity,
                         (int)kv_dim) != 0)
            return false;
    }

    // allocate space for the tokens we'll generate

    if(request->max_new_tokens > SIZE_MAX / sizeof(uint32_t))
        return false;

    request->generated = malloc(request->max_new_tokens * sizeof(uint32_t));

    if(!request->generated)
        return false;

    request->prefill_processed = 0;
    request->generated_count = 0;
    request->state = PREFILL;

    return true;
}

/*
 * frees all the resources owned by a request.
 * the original prompt is not freed because the request
 * doesn't own the prompt string.
 */

void qwen3_request_free(Qwen3Request* request, size_t num_layers) {
    if(!request)
        return;

    if(request->caches) {
        for(size_t i = 0; i < num_layers; i++) {
            kv_cache_free(&request->caches[i]);
        }

        free(request->caches);
    }

    free(request->prompt_ids.items);
    free(request->generated);

    request->caches = NULL;
    request->prompt_ids.items = NULL;
    request->prompt_ids.count = 0;
    request->prefill_processed = 0;
    request->generated = NULL;
    request->generated_count = 0;
    request->state = FINISHED;
}

/*
 * construct batch tokens from the scheduler's plan. all scheduling
 * decisions have already been made; this function only packs the
 * selected tokens and validates their positions.
 *
 * decode tokens are packed first, followed by prefill chunks in slot
 * order. prefill progress is committed only after a successful forward.
 */

bool qwen3_build_batch(Qwen3Request* requests,
                       size_t num_requests,
                       const SchedulePlan* plan,
                       BatchToken* batch,
                       size_t batch_capacity,
                       size_t* batch_size) {
    if(!requests || !plan || !batch || !batch_size || num_requests == 0 ||
       num_requests > MAX_ACTIVE_REQUESTS)
        return false;

    *batch_size = 0;
    size_t total = 0;

    // validate the plan before writing any batch tokens

    for(size_t i = 0; i < num_requests; i++) {
        const Qwen3Request* request = &requests[i];
        const size_t count = plan->tokens[i];

        if(count > batch_capacity - total)
            return false;

        total += count;

        if(request->state == EMPTY || request->state == FINISHED) {
            if(count != 0)
                return false;
            continue;
        }

        if(request->seq_id != i || !request->prompt_ids.items ||
           request->prompt_ids.count == 0)
            return false;

        if(request->state == DECODE) {
            if(count != 1 || !request->generated ||
               request->generated_count == 0 ||
               request->generated_count >= request->max_new_tokens ||
               request->prefill_processed != request->prompt_ids.count ||
               request->generated_count - 1 >
                   SIZE_MAX - request->prompt_ids.count)
                return false;

        } else if(request->state == PREFILL) {
            if(request->prefill_processed >= request->prompt_ids.count ||
               count > request->prompt_ids.count - request->prefill_processed)
                return false;
        } else {
            return false;
        }
    }

    // pack the decode tokens selected by the scheduler

    for(size_t i = 0; i < num_requests; i++) {
        const Qwen3Request* request = &requests[i];

        if(request->state != DECODE)
            continue;

        batch[(*batch_size)++] = (BatchToken){
            .token_id = request->generated[request->generated_count - 1],
            .seq_id = request->seq_id,
            .position =
                request->prompt_ids.count + request->generated_count - 1,
            .needs_logits = true};
    }

    // pack exactly the number of prefill tokens assigned to each slot

    for(size_t i = 0; i < num_requests; i++) {
        const Qwen3Request* request = &requests[i];

        if(request->state != PREFILL)
            continue;

        for(size_t j = 0; j < plan->tokens[i]; j++) {
            size_t position = request->prefill_processed + j;

            batch[(*batch_size)++] = (BatchToken){
                .token_id = request->prompt_ids.items[position],
                .seq_id = request->seq_id,
                .position = position,
                .needs_logits = (position == request->prompt_ids.count - 1)};
        }
    }

    return true;
}

/*
 * destroys the engine and frees all the resources associated
 * with it, including the individual requests, their kv caches,
 * the model and the tokenizer.
 */

void qwen3_engine_destroy(Qwen3Engine* engine) {
    if(!engine)
        return;

    if(engine->model) {
        for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++) {
            qwen3_request_free(&engine->active[i],
                               engine->model->config.num_layers);
        }

        destroy_model(engine->model);
        free(engine->model);
    }

    if(engine->tokenizer)
        destroy_tokenizer(engine->tokenizer);

    free(engine->batch);
    free(engine->logits);

    *engine = (Qwen3Engine){0};
}

bool qwen3_engine_prepare_buffers(Qwen3Engine* engine) {
    // allocate a fixed batch buffer for our global token budget

    if(!engine->batch) {
        if(MAX_BATCH_TOKENS > SIZE_MAX / sizeof(BatchToken))
            return false;

        engine->batch = malloc(MAX_BATCH_TOKENS * sizeof(BatchToken));

        if(!engine->batch)
            return false;

        engine->batch_capacity = MAX_BATCH_TOKENS;
    }

    // allocate one logits row for each possible active slot

    if(!engine->logits) {
        size_t vocab_size = engine->model->config.vocab_size;

        if(vocab_size == 0 || vocab_size > SIZE_MAX / MAX_ACTIVE_REQUESTS)
            return false;

        size_t count = MAX_ACTIVE_REQUESTS * vocab_size;

        if(count > SIZE_MAX / sizeof(float))
            return false;

        engine->logits = malloc(count * sizeof(float));

        if(!engine->logits)
            return false;
    }

    return true;
}

// commit successfully processed prompt tokens before sampling.
// incomplete prefills remain in the prefill state for the next batch.

bool qwen3_engine_commit_prefill(Qwen3Engine* engine) {
    size_t processed[MAX_ACTIVE_REQUESTS];

    for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++)
        processed[i] = engine->active[i].prefill_processed;

    for(size_t t = 0; t < engine->batch_size; t++) {
        const BatchToken* token = &engine->batch[t];

        if(token->seq_id >= MAX_ACTIVE_REQUESTS)
            return false;

        Qwen3Request* request = &engine->active[token->seq_id];

        if(request->state == PREFILL) {
            if(token->position != processed[token->seq_id] ||
               token->position >= request->prompt_ids.count ||
               token->needs_logits !=
                   (token->position == request->prompt_ids.count - 1))
                return false;

            processed[token->seq_id]++;
        } else if(request->state != DECODE) {
            return false;
        }
    }

    for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++)
        engine->active[i].prefill_processed = processed[i];

    return true;
}

bool qwen3_engine_sample(Qwen3Engine* engine) {
    size_t vocab_size = engine->model->config.vocab_size;

    for(size_t t = 0; t < engine->batch_size; t++) {
        BatchToken* token = &engine->batch[t];

        if(!token->needs_logits)
            continue;

        if(token->seq_id >= MAX_ACTIVE_REQUESTS)
            return false;

        Qwen3Request* request = &engine->active[token->seq_id];

        if(request->state != PREFILL && request->state != DECODE)
            return false;

        if(request->prefill_processed != request->prompt_ids.count ||
           request->generated_count >= request->max_new_tokens)
            return false;

        const float* logits = engine->logits + token->seq_id * vocab_size;

        uint32_t next_token = argmax(logits, vocab_size);

        // stop generation if we encounter an end token

        if(next_token == QWEN3_IM_END || next_token == 151643) {
            request->state = FINISHED;
            continue;
        }

        request->generated[request->generated_count++] = next_token;

        if(request->generated_count >= request->max_new_tokens)
            request->state = FINISHED;
        else
            request->state = DECODE;
    }

    return true;
}

bool qwen3_engine_retire(Qwen3Engine* engine) {
    struct Qwen3Tokenizer* tokenizer = engine->tokenizer;

    for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++) {
        Qwen3Request* request = &engine->active[i];

        if(request->state != FINISHED)
            continue;

        // calculate how much space we need for the decoded response

        size_t output_capacity = 1;

        for(size_t j = 0; j < request->generated_count; j++) {
            uint32_t token_id = request->generated[j];

            if(token_id >= tokenizer->vocab_size || !tokenizer->vocab[token_id])
                return false;

            size_t piece_length = strlen(tokenizer->vocab[token_id]);

            if(piece_length > SIZE_MAX - output_capacity)
                return false;

            output_capacity += piece_length;
        }

        char* decoded = malloc(output_capacity);

        if(!decoded)
            return false;

        bool decoded_ok = qwen3_decode(tokenizer,
                                       request->generated,
                                       request->generated_count,
                                       decoded,
                                       output_capacity);

        if(!decoded_ok) {
            free(decoded);
            return false;
        }

        printf("\nRequest %u: %s\n", request->request_id, decoded);

        free(decoded);

        printf("[retire] request %u -> slot %zu freed\n",
               request->request_id,
               i);

        // release everything owned by the completed request

        qwen3_request_free(request, engine->model->config.num_layers);

        // reset the slot so another request can occupy it

        *request = (Qwen3Request){0};

        engine->active_count--;
    }

    return true;
}

// we need a function that takes requests from the waiting queue and places them
// into available active slots.

bool qwen3_engine_admit(Qwen3Engine* engine) {
    for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++) {
        if(request_queue_empty(&engine->waiting))
            break;

        Qwen3Request* request = &engine->active[i];

        if(request->state != EMPTY)
            continue;

        // arrival order belongs to the request, not the reusable slot.
        // fifo admission preserves the order in which requests were queued.

        if(engine->next_arrival_order == UINT64_MAX)
            return false;

        IncomingRequest incoming = engine->waiting.items[engine->waiting.head];

        *request = (Qwen3Request){.request_id = incoming.request_id,
                                  .seq_id = i,
                                  .prompt = incoming.prompt,
                                  .max_new_tokens = incoming.max_new_tokens,
                                  .state = PREFILL};

        if(!qwen3_request_init(engine->model, engine->tokenizer, request)) {
            qwen3_request_free(request, engine->model->config.num_layers);
            *request = (Qwen3Request){0};
            return false;
        }

        request_queue_pop(&engine->waiting, &incoming);

        request->arrival_order = engine->next_arrival_order++;
        engine->active_count++;

        printf("[admit] request %u -> slot %zu\n", request->request_id, i);
    }

    return true;
}

bool qwen3_schedule(Qwen3Engine* engine, SchedulePlan* plan) {
    if(!engine || !plan)
        return false;

    if(!qwen3_engine_admit(engine))
        return false;

    memset(plan, 0, sizeof(*plan));

    size_t remaining = MAX_BATCH_TOKENS;
    size_t pending[MAX_ACTIVE_REQUESTS] = {0};

    // 1. prioritize decode and calculate pending prefill tokens

    for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++) {
        Qwen3Request* request = &engine->active[i];

        if(request->state == DECODE) {
            if(remaining == 0)
                return false;

            plan->tokens[i] = 1;
            remaining--;

        } else if(request->state == PREFILL) {
            if(request->prefill_processed >= request->prompt_ids.count)
                return false;

            pending[i] = request->prompt_ids.count - request->prefill_processed;
        }
    }

    // 2. distribute the remaining prefill budget

    switch(engine->policy) {
        case SCHED_ROUND_ROBIN: {
            while(remaining > 0) {
                bool assigned = false;

                for(size_t i = 0; i < MAX_ACTIVE_REQUESTS && remaining > 0;
                    i++) {
                    if(pending[i] == 0)
                        continue;

                    plan->tokens[i]++;
                    pending[i]--;
                    remaining--;
                    assigned = true;
                }

                if(!assigned)
                    break;
            }

            break;
        }

        case SCHED_FCFS:
        case SCHED_SHORTEST_PREFILL: {
            while(remaining > 0) {
                size_t best = SIZE_MAX;

                // find the next request to prioritize

                for(size_t i = 0; i < MAX_ACTIVE_REQUESTS; i++) {
                    if(pending[i] == 0)
                        continue;

                    if(best == SIZE_MAX) {
                        best = i;
                        continue;
                    }

                    bool older = engine->active[i].arrival_order <
                                 engine->active[best].arrival_order;

                    if(engine->policy == SCHED_FCFS) {
                        if(older)
                            best = i;

                    } else {
                        if(pending[i] < pending[best] ||
                           (pending[i] == pending[best] && older))
                            best = i;
                    }
                }

                if(best == SIZE_MAX)
                    break;

                // give the selected request as much budget as it needs

                size_t count =
                    pending[best] < remaining ? pending[best] : remaining;

                plan->tokens[best] += count;
                pending[best] -= count;
                remaining -= count;
            }

            break;
        }

        default:
            return false;
    }

    return true;
}

bool qwen3_generate(Qwen3Engine* engine) {
    if(!engine || !engine->model || !engine->tokenizer)
        return false;

    size_t iteration = 0;

    while(!request_queue_empty(&engine->waiting) || engine->active_count > 0) {
        // admit requests and decide how many tokens each slot receives

        SchedulePlan plan = {0};

        if(!qwen3_schedule(engine, &plan))
            return false;

        // ensure our buffers can hold the current batch

        if(!qwen3_engine_prepare_buffers(engine))
            return false;

        // construct a batch of prefill and decode tokens

        if(!qwen3_build_batch(engine->active,
                              MAX_ACTIVE_REQUESTS,
                              &plan,
                              engine->batch,
                              engine->batch_capacity,
                              &engine->batch_size))
            return false;

        if(engine->batch_size == 0)
            return false;

        size_t decode_tokens = 0;

        for(size_t t = 0; t < engine->batch_size; t++) {
            if(engine->active[engine->batch[t].seq_id].state == DECODE)
                decode_tokens++;
        }

        printf(
            "[step %zu] active=%zu waiting=%zu tokens=%zu prefill=%zu "
            "decode=%zu\n",
            iteration++,
            engine->active_count,
            engine->waiting.count,
            engine->batch_size,
            engine->batch_size - decode_tokens,
            decode_tokens);

        // process the current batch

        if(!qwen3_forward(engine->model,
                          engine->active,
                          MAX_ACTIVE_REQUESTS,
                          engine->batch,
                          engine->batch_size,
                          engine->logits))
            return false;

        // only advance prefill progress after a successful forward pass

        if(!qwen3_engine_commit_prefill(engine))
            return false;

        // sample only requests whose batch token needs logits

        if(!qwen3_engine_sample(engine))
            return false;

        // return completed responses and free their slots

        if(!qwen3_engine_retire(engine))
            return false;
    }

    return true;
}

int main(int argc, char** argv) {
    const char* policy_name = "rr";
    SchedulingPolicy policy = SCHED_ROUND_ROBIN;

    if(argc == 4 && strcmp(argv[2], "--policy") == 0) {
        policy_name = argv[3];
    } else if(argc != 2) {
        fprintf(stderr, "Usage: %s model.gguf [--policy rr|fcfs|shortest]\n",
                argv[0]);
        return 1;
    }

    if(strcmp(policy_name, "rr") == 0)
        policy = SCHED_ROUND_ROBIN;
    else if(strcmp(policy_name, "fcfs") == 0)
        policy = SCHED_FCFS;
    else if(strcmp(policy_name, "shortest") == 0)
        policy = SCHED_SHORTEST_PREFILL;
    else {
        fprintf(stderr, "Unknown scheduling policy: %s\n", policy_name);
        return 1;
    }

    _Static_assert(sizeof(block_q8_0) == 34, "Invalid Q8_0 block size");

    struct Qwen3Tokenizer tokenizer = {0};

    struct Qwen3Model* model = prepare_model(argv[1], &tokenizer);

    if(!model) {
        fprintf(stderr, "Failed to prepare model\n");
        return 1;
    }

    printf(
        "Loaded Qwen3 GGUF successfully: "
        "%u layers, %llu tensors, %u hidden size\n",
        model->config.num_layers,
        (unsigned long long)model->header.tensor_count,
        model->config.hidden_size);

    Qwen3Engine engine = {
        .model = model,
        .tokenizer = &tokenizer,
        .policy = policy,
        .next_arrival_order = 0
    };

    printf("Scheduling policy: %s (batch budget: %zu tokens)\n",
           policy_name, (size_t)MAX_BATCH_TOKENS);

    IncomingRequest requests[] = {
        {.request_id = 100,
         .prompt = "What is a computer? /no_think",
         .max_new_tokens = 8},
        {.request_id = 101,
         .prompt = "What is gravity? /no_think",
         .max_new_tokens = 32},
        {.request_id = 102,
         .prompt = "How does the internet work? /no_think",
         .max_new_tokens = 24},
        {.request_id = 103,
         .prompt = "What is electricity? /no_think",
         .max_new_tokens = 16},
        {.request_id = 104,
         .prompt = "What is machine learning? /no_think",
         .max_new_tokens = 24},
        {.request_id = 105,
         .prompt = "Why is the sky blue? /no_think",
         .max_new_tokens = 16}};

    size_t num_requests = sizeof(requests) / sizeof(requests[0]);

    for(size_t i = 0; i < num_requests; i++) {
        if(!qwen3_engine_submit(&engine, requests[i])) {
            fprintf(stderr, "Failed to submit request\n");

            qwen3_engine_destroy(&engine);

            return 1;
        }
    }

    bool success = qwen3_generate(&engine);

    if(!success)
        fprintf(stderr, "Generation failed\n");

    qwen3_engine_destroy(&engine);

    return success ? 0 : 1;
}
