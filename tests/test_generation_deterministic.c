
#include <stdio.h>
#include <string.h>

#include "model.h"
#include "generation.h"

int main(void)
{
    const float identity[] = {
        1, 0,
        0, 1
    };

    const float zeros[] = {0, 0};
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

    int tokens_a[6] = {0, 1};
    int tokens_b[6] = {0, 1};

    int count_a = 2;
    int count_b = 2;

    if (generate_tokens(
            &model, tokens_a, &count_a, 6, 4) != 0) {
        puts("GENERATION A FAILED");
        return 1;
    }

    if (generate_tokens(
            &model, tokens_b, &count_b, 6, 4) != 0) {
        puts("GENERATION B FAILED");
        return 1;
    }

    if (count_a != 6 || count_b != 6) {
        puts("INCORRECT TOKEN COUNT");
        return 1;
    }

    if (tokens_a[0] != 0 || tokens_a[1] != 1) {
        puts("PROMPT WAS MODIFIED");
        return 1;
    }

    if (memcmp(tokens_a, tokens_b, sizeof(tokens_a)) != 0) {
        puts("GENERATION IS NOT DETERMINISTIC");
        return 1;
    }

    const int expected[] = {0, 1, 2, 2, 2, 2};

    if (memcmp(tokens_a, expected, sizeof(expected)) != 0) {
        puts("UNEXPECTED TOKEN SEQUENCE");
        return 1;
    }

    puts("PASS: exact expected token sequence");

    for (int i = 2; i < count_a; i++) {
        if (tokens_a[i] < 0 ||
            tokens_a[i] >= model.vocab_size) {
            puts("INVALID GENERATED TOKEN");
            return 1;
        }
    }

    printf("Generated token sequence:");

    for (int i = 0; i < count_a; i++)
        printf(" %d", tokens_a[i]);

    printf("\n");

    puts("PASS: prompt preserved");
    puts("PASS: exact token count");
    puts("PASS: deterministic output");
    puts("PASS: context window rollover");
    puts("GENERATION DETERMINISTIC TEST PASS");

    return 0;
}
