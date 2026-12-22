
#include <stdio.h>
#include <math.h>
#include "tensor.h"

int main(void)
{
    /* Test 1: Matrix multiplication */

    float A[] = {
        1, 2,
        3, 4
    };

    float B[] = {
        5, 6,
        7, 8
    };

    float C[4] = {0};

    float expected[] = {
        19, 22,
        43, 50
    };

    matmul(A, B, C, 2, 2, 2);

    for (int i = 0; i < 4; i++) {
        printf("C[%d] = %.2f\n", i, C[i]);

        if (fabsf(C[i] - expected[i]) > 0.0001f) {
            printf("Matrix multiplication FAIL\n");
            return 1;
        }
    }

    printf("Matrix multiplication PASS\n\n");


    /* Test 2: Softmax */

    float input[] = {1.0f, 2.0f, 3.0f};
    float output[3];

    softmax(input, output, 3);

    float sum = output[0] + output[1] + output[2];

    printf("Softmax: %.4f %.4f %.4f\n",
           output[0], output[1], output[2]);

    printf("Probability sum: %.4f\n", sum);

    if (fabsf(sum - 1.0f) > 0.0001f) {
        printf("Softmax FAIL\n");
        return 1;
    }

    printf("Softmax PASS\n");

    return 0;
}

