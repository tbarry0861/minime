#include <stdio.h>
#include <math.h>

#include "transformer.h"

int main(void)
{
    const int seq_len = 1;
    const int embed_dim = 2;
    const int hidden_dim = 2;

    float input[] = {
        1.0f, -1.0f
    };

    float W1[] = {
        1, 0,
        0, 1
    };

    float b1[] = {
        0.5f, -0.5f
    };

    float W2[] = {
        1, 0,
        0, 1
    };

    float b2[] = {
        0.1f, -0.2f
    };

    float output[2] = {0};

    int status = feed_forward(
        input,
        W1, b1,
        W2, b2,
        output,
        seq_len, embed_dim, hidden_dim
    );

    if (status != 0) {
        puts("FFN execution FAILED");
        return 1;
    }

    const float expected[] = {
        1.499572f,
        -0.300428f
    };

    for (int i = 0; i < 2; i++) {
        printf("output[%d] = %.6f\n", i, output[i]);

        if (!isfinite(output[i]) ||
            fabsf(output[i] - expected[i]) > 0.0001f) {
            printf("FFN numerical mismatch at index %d\n", i);
            return 1;
        }
    }

    puts("FFN PASS");
    return 0;
}