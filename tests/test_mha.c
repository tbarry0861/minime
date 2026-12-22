
#include <stdio.h>
#include <math.h>
#include "mha.h"

int main(void)
{
     float X[] = {
        1, 0, 1, 0,
        0, 1, 0, 1
    };

    float WQ[] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    };

    float WK[16];
    float WV[16];
    float WO[16];

    for (int i = 0; i < 16; i++) {
        WK[i] = WQ[i];
        WV[i] = WQ[i];
        WO[i] = WQ[i];
    }

    float output[8] = {0};
    
    if (multi_head_attention(
            X, WQ, WK, WV, WO,
            output, 2, 4, 2) != 0) {
        printf("MHA FAIL: execution returned error\n");
        return 1;
    } 

    const float expected[] = {
        1.0f, 0.0f, 1.0f, 0.0f,
        0.330238f, 0.669762f,
        0.330238f, 0.669762f
    };

    for (int i = 0; i < 8; i++) {
        printf("output[%d] = %.6f\n", i, output[i]);

        if (!isfinite(output[i]) ||
            fabsf(output[i] - expected[i]) > 0.0001f) {
            printf("MHA FAIL: numerical mismatch at index %d\n", i);
            return 1;
        }
    }

        /* Failure test: NULL input */
    if (multi_head_attention(
            NULL, WQ, WK, WV, WO, output,
            2, 4, 2) != -1) {
        printf("MHA FAIL: NULL input accepted\n");
        return 1;
    }

    /* Failure test: invalid head dimensions */
    if (multi_head_attention(
            X, WQ, WK, WV, WO, output,
            2, 4, 3) != -1) {
        printf("MHA FAIL: invalid head dimensions accepted\n");
        return 1;
    }

    printf("MHA PASS\n");

    return 0;
}
