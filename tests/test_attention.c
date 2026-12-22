
#include <stdio.h>
#include <math.h>
#include "attention.h"

int main(void)
{
    /*
     * Three tokens, each with two dimensions.
     */

    float Q[] = {
        1, 0,
        0, 1,
        1, 1
    };

    float K[] = {
        1, 0,
        0, 1,
        1, 1
    };

    float V[] = {
        10, 0,
        0, 10,
        10, 10
    };

    float output[6] = {0};

    attention(Q, K, V, output, 3, 2);

    for (int i = 0; i < 3; i++) {
        printf("Token %d: %.4f %.4f\n",
               i + 1,
               output[i * 2],
               output[i * 2 + 1]);
    }

    /*
     * First token can only attend to itself.
     * Therefore its output must equal V[0].
     */

    if (fabsf(output[0] - 10.0f) > 0.0001f ||
        fabsf(output[1]) > 0.0001f) {
        printf("Attention FAIL\n");
        return 1;
    }

    printf("Attention PASS\n");

    return 0;
}

