#include <stdio.h>
#include <math.h>

#include "transformer.h"

int main(void)
{
    const int seq_len = 2;
    const int embed_dim = 4;
    const int hidden_dim = 4;
    const int num_heads = 2;

    float input[] = {
        1.0f, 2.0f, 3.0f, 4.0f,
        2.0f, 1.0f, 4.0f, 3.0f
    };

    float identity[] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    float gamma[] = {1, 1, 1, 1};
    float beta[] = {0, 0, 0, 0};
    float bias[] = {0, 0, 0, 0};

    float output[8] = {0};

    int status = transformer_block(
        input,
        identity, identity, identity, identity,
        gamma, beta,
        identity, bias,
        identity, bias,
        gamma, beta,
        output,
        seq_len, embed_dim, num_heads, hidden_dim
    );

    if (status != 0) {
        puts("Transformer block execution FAIL");
        return 1;
    }

    puts("Transformer block output:");
    const float expected[] = {
        -1.169588f, -0.597449f,  0.286069f, 1.480968f,
        -0.743481f, -1.139945f,  1.374204f, 0.509222f
    };

    for (int i = 0; i < 8; i++) {
        if (!isfinite(output[i]) ||
            fabsf(output[i] - expected[i]) > 0.0001f) {
            printf(
                "Transformer block FAIL: index %d, "
                "expected %.6f, got %.6f\n",
                i, expected[i], output[i]
            );
            return 1;
        }
    }

    puts("TRANSFORMER BLOCK PASS");
    return 0;
}