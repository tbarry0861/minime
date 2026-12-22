#include <stdio.h>
#include "sampling.h"

int main(void)
{
    float logits[] = {
        1.2f, 3.5f, -0.4f, 8.1f, 2.7f
    };

    int token_id = -1;

    if (sample_greedy(logits, 5, &token_id) != 0) {
        puts("Sampling FAILED");
        return 1;
    }

    if (token_id != 3) {
        puts("Sampling FAILED");
        return 1;
    }

    printf("Selected token: %d\n", token_id);
    puts("GREEDY SAMPLING PASS");

    return 0;
}