#include <stdio.h>
#include "embedding.h"

int main(void)
{
    const int seq_len = 1;
    const int embed_dim = 2;
    const int vocab_size = 3;

    float input[] = {2, 3};

    /* 2 x 3 projection matrix */
    float weights[] = {
        1, 0, 1,
        0, 1, 1
    };

    float bias[] = {10, 20, 30};
    float logits[3] = {0};

    float expected[] = {12, 23, 35};

    if (vocabulary_projection(
            input, weights, bias, logits,
            seq_len, embed_dim, vocab_size) != 0) {
        puts("Projection FAILED");
        return 1;
    }

    for (int i = 0; i < vocab_size; i++) {
        if (logits[i] != expected[i]) {
            puts("Projection FAILED");
            return 1;
        }
    }

    puts("VOCABULARY PROJECTION PASS");
    return 0;
}