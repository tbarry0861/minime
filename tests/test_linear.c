
#include <stdio.h>
#include <math.h>
#include "tensor.h"

int main(void)
{
    float X[] = {
        1, 2,
        3, 4
    };

    float W[] = {
        1, 0,
        0, 1
    };

    float bias[] = {10, 20};

    float Y[4] = {0};

    float expected[] = {
        11, 22,
        13, 24
    };

    linear(X, W, bias, Y, 2, 2, 2);

    for (int i = 0; i < 4; i++) {
        printf("Y[%d] = %.2f\n", i, Y[i]);

        if (fabsf(Y[i] - expected[i]) > 0.0001f) {
            printf("Linear FAIL\n");
            return 1;
        }
    }

    printf("Linear PASS\n");

    return 0;
}

