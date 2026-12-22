// Greedy next-token selection

#include <math.h>
#include "sampling.h"

int sample_greedy(
    const float *logits,
    int vocab_size,
    int *token_id
)
{
    if (!logits || !token_id || vocab_size <= 0)
        return -1;

    int best = 0;

    if (!isfinite(logits[0]))
        return -1;

    for (int i = 1; i < vocab_size; i++) {
        if (!isfinite(logits[i]))
            return -1;

        if (logits[i] > logits[best])
            best = i;
    }

    *token_id = best;
    return 0;
}