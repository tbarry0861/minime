#include <stdio.h>
#include "embedding.h"

int main(void)
{
    const int vocab_size = 4;
    const int embed_dim = 3;
    const int seq_len = 2;

    float table[] = {
        1, 2, 3,
        4, 5, 6,
        7, 8, 9,
        10, 11, 12
    };

    int token_ids[] = {1, 3};
    float output[6] = {0};

    if (token_embedding(
            token_ids, table, output,
            seq_len, vocab_size, embed_dim) != 0) {
        puts("Embedding FAILED");
        return 1;
    }

    float expected[] = {4, 5, 6, 10, 11, 12};

    for (int i = 0; i < 6; i++) {
        if (output[i] != expected[i]) {
            puts("Embedding FAILED");
            return 1;
        }
    }

    puts("EMBEDDING PASS");
    return 0;
}