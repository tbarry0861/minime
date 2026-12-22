
#include <stdio.h>
#include <math.h>
#include "tensor.h"

int main(void)
{
    float input[] = {
        1, 2, 3, 4
    };

    float gamma[] = {
        1, 1, 1, 1
    };

    float beta[] = {
        0, 0, 0, 0
    };

    float output[4];

   if (layer_norm(
        input, gamma, beta,
        output, 1, 4
    ) != 0) {
        printf("layer_norm failed\n");
        return 1;
    }

    float sum = 0.0f;

    for (int i = 0; i < 4; i++) {
        printf("output[%d] = %.4f\n", i, output[i]);
        sum += output[i];
    }

    if (fabsf(sum) > 0.0001f) {
        printf("LayerNorm FAIL\n");
        return 1;
    }

    printf("LayerNorm PASS\n");

    return 0;
}
