#include <stdio.h>
#include "embedding.h"

int main(void)
{
    const int seq_len = 2;
    const int embed_dim = 3;
    const int max_seq_len = 4;

    float tokens[] = {
        1, 2, 3,
        4, 5, 6
    };

    float positions[] = {
        10, 20, 30,
        40, 50, 60,
        70, 80, 90,
        100, 110, 120
    };

    float expected[] = {
        11, 22, 33,
        44, 55, 66
    };

    if (add_positional_embedding(
            tokens, positions,
            seq_len, max_seq_len, embed_dim) != 0) {
        puts("Position embedding FAILED");
        return 1;
    }

    for (int i = 0; i < seq_len * embed_dim; i++) {
        if (tokens[i] != expected[i]) {
            puts("Position embedding FAILED");
            return 1;
        }
    }

    puts("POSITION EMBEDDING PASS");
    return 0;
}
