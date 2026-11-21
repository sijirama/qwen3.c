#define QWEN3_TEST
#include "main.c"

static void free_infos(struct GGUFTensorInfo* infos, uint64_t count) {
    if(!infos)
        return;
    for(uint64_t i = 0; i < count; i++)
        free(infos[i].name);
    free(infos);
}

static void free_tokenizer(struct Qwen3Tokenizer* tokenizer) {
    if(!tokenizer)
        return;
    for(uint64_t i = 0; i < tokenizer->vocab_size; i++)
        free(tokenizer->vocab[i]);
    for(uint64_t i = 0; i < tokenizer->merge_count; i++)
        free(tokenizer->merges[i]);
    free(tokenizer->vocab);
    free(tokenizer->merges);
}

int main(int argc, char** argv) {
    if(argc != 2) {
        fprintf(stderr, "Usage: %s model.gguf\n", argv[0]);
        return 1;
    }

    FILE* file = fopen(argv[1], "rb");
    if(!file) {
        perror("fopen");
        return 1;
    }

    struct GGUFHeader header = {0};
    struct Qwen3Config config = {0};
    struct Qwen3Tokenizer tokenizer = {0};
    struct GGUFTensorInfo* infos = NULL;
    struct Qwen3Model model = {0};
    float* logits = NULL;
    int result = 1;

    if(!read_gguf_header(file, &header) ||
       !read_gguf_metadata(file, &header, &config, &tokenizer) ||
       !read_gguf_tensor_infos(file, &header, &infos)) {
        fprintf(stderr, "forward test: GGUF parsing failed\n");
        goto cleanup;
    }

    long position = ftell(file);
    if(position < 0)
        goto cleanup;

    uint64_t offset = (uint64_t)position;
    uint64_t tensor_data_start = offset + (32 - (offset % 32)) % 32;
    model.header = header;
    model.config = config;

    if(!qwen3_map_file(argv[1], infos, tensor_data_start, &model)) {
        fprintf(stderr, "forward test: tensor mapping failed\n");
        goto cleanup;
    }

    if(config.vocab_size != 151936 || model.token_embedding.type != 8 ||
       model.token_embedding.shape[0] != 1024 ||
       model.token_embedding.shape[1] != 151936) {
        fprintf(stderr, "forward test: unexpected embedding metadata\n");
        goto cleanup;
    }

    if(model.output.data != model.token_embedding.data) {
        fprintf(stderr, "forward test: expected tied LM-head embeddings\n");
        goto cleanup;
    }

    if(model.layers[0].attn_norm.type != 0 ||
       model.layers[0].attn_norm.shape[0] != 1024) {
        fprintf(stderr, "forward test: unexpected RMSNorm metadata\n");
        goto cleanup;
    }

    const uint32_t token_ids[] = {9707, 1879, 0};
    const size_t n_tokens = sizeof(token_ids) / sizeof(token_ids[0]);
    const size_t logit_count = n_tokens * config.vocab_size;
    logits = malloc(logit_count * sizeof(float));
    if(!logits) {
        fprintf(stderr, "forward test: logits allocation failed\n");
        goto cleanup;
    }

    if(!qwen3_forward(&model, token_ids, n_tokens, logits)) {
        fprintf(stderr, "forward test: qwen3_forward failed\n");
        goto cleanup;
    }

    for(size_t i = 0; i < logit_count; i++) {
        if(!isfinite(logits[i])) {
            fprintf(stderr, "forward test: non-finite logit at index %zu\n", i);
            goto cleanup;
        }
    }

    printf("forward test passed: %zu tokens x %u logits, tied Q8_0 LM head\n",
           n_tokens, config.vocab_size);
    result = 0;

cleanup:
    free(logits);
    destroy_model(&model);
    free_infos(infos, header.tensor_count);
    free_tokenizer(&tokenizer);
    fclose(file);
    return result;
}
