#include <stdio.h>

#include "inference.h"
#include "embedding.h"
#include "tensor.h"

int main(void)
{
    const float identity[] = {
        1, 0,
        0, 1
    };

    const float zeros[] = {0, 0, 0};
    const float ones[] = {1, 1};
    
    const float token_table[] = {
        1, 0,
        0, 1,
        1, 1
    };

    const float position_table[] = {
        0, 0,
        0, 0
    };

    const float vocab_weights[] = {
        1, 0, -1,
        0, 1, -1
    };

    const float *WQ[] = {identity};
    const float *WK[] = {identity};
    const float *WV[] = {identity};
    const float *WO[] = {identity};

    const float *gamma1[] = {ones};
    const float *beta1[] = {zeros};

    const float *W1[] = {identity};
    const float *b1[] = {zeros};
    const float *W2[] = {identity};
    const float *b2[] = {zeros};

    const float *gamma2[] = {ones};
    const float *beta2[] = {zeros};

    TTModel model = {
        .vocab_size = 3,
        .max_seq_len = 2,
        .embed_dim = 2,
        .num_heads = 1,
        .hidden_dim = 2,
        .num_layers = 1,

        .token_embeddings = token_table,
        .position_embeddings = position_table,

        .WQ = WQ,
        .WK = WK,
        .WV = WV,
        .WO = WO,

        .gamma1 = gamma1,
        .beta1 = beta1,

        .W1 = W1,
        .b1 = b1,
        .W2 = W2,
        .b2 = b2,

        .gamma2 = gamma2,
        .beta2 = beta2,

        .final_gamma = ones,
        .final_beta = zeros,

        .vocab_weights = vocab_weights,
        .vocab_bias = zeros
    };

    int tokens[] = {0, 1};
    int next_token = -1;

    if (inference_next_token(
            &model, tokens, 2, &next_token) != 0) {
        puts("INFERENCE FAIL: inference_next_token returned error");
        return 1;
    }

    if (next_token != 1) {
        printf("INFERENCE FAIL: expected token 1, got %d\n",
           next_token);
        return 1;
    }

    if (next_token != 1) {
        printf("INFERENCE FAIL: expected token 1, got %d\n",
               next_token);
        return 1;
    }

    printf("Next token ID: %d\n", next_token);
    puts("INFERENCE PASS");

    return 0;
}