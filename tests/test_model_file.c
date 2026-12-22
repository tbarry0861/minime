
#include <stdio.h>
#include <math.h>

#include "model_file.h"
#include "inference.h"

int main(void)
{
    TTModelStorage storage = {0};

    if (ttm_load_file("model/weights.ttm", &storage) != 0) {
        fprintf(stderr, "model file load failed\n");
        return 1;
    }

    TTModel *m = &storage.model;

    if (m->vocab_size != 256 ||
        m->max_seq_len != 64 ||
        m->embed_dim != 64 ||
        m->num_heads != 4 ||
        m->hidden_dim != 256 ||
        m->num_layers != 2) {
        fprintf(stderr, "model dimensions incorrect\n");
        ttm_free(&storage);
        return 1;
    }

    if (!m->token_embeddings ||
        !m->position_embeddings ||
        !m->WQ || !m->WK || !m->WV || !m->WO ||
        !m->vocab_weights || !m->vocab_bias) {
        fprintf(stderr, "model pointers missing\n");
        ttm_free(&storage);
        return 1;
    }

    int tokens[] = {72, 105};
    int next_token = -1;

    if (inference_next_token(m, tokens, 2, &next_token) != 0) {
        fprintf(stderr, "inference failed\n");
        ttm_free(&storage);
        return 1;
    }

    if (next_token < 0 || next_token >= m->vocab_size) {
        fprintf(stderr, "invalid output token\n");
        ttm_free(&storage);
        return 1;
    }

    printf("MODEL FILE PASS\n");
    printf("Dimensions: vocab=%d context=%d embed=%d heads=%d layers=%d\n",
           m->vocab_size, m->max_seq_len, m->embed_dim,
           m->num_heads, m->num_layers);
    printf("Next token: %d\n", next_token);

    ttm_free(&storage);
    return 0;
}
