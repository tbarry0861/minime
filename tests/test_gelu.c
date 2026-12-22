
#include <stdio.h>
#include <math.h>
#include "tensor.h"

int main(void)
{
    float values[] = {
        -2.0f,
        -1.0f,
         0.0f,
         1.0f,
         2.0f
    };

    if(gelu(values, 5) != 0) {
        printf("GELU FAIL\n");
        return 1;
    }

    for (int i = 0; i < 5; i++)
        printf("GELU[%d] = %.6f\n", i, values[i]);

    if (fabsf(values[2]) > 0.0001f) {
        printf("GELU FAIL\n");
        return 1;
    }

    if (!(values[0] < 0.0f &&
          values[1] < 0.0f &&
          values[3] > 0.0f &&
          values[4] > 0.0f)) {
        printf("GELU FAIL\n");
        return 1;
    }

    printf("GELU PASS\n");

    return 0;
}
