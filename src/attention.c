
// Attention calculations

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "attention.h"
#include "tensor.h"
#include "tt_alloc.h"

int attention(
    const float *Q,
    const float *K,
    const float *V,
    float *output,
    int seq_len,
    int head_dim
)
{
    if (!Q || !K || !V || !output ||
        seq_len <= 0 || head_dim <= 0)
        return -1;

    size_t n = (size_t)seq_len;

    if (n > SIZE_MAX / n)
        return -1;

    size_t score_count = n * n;

    if (score_count > SIZE_MAX / sizeof(float))
        return -1;

    float *scores = tt_alloc(score_count * sizeof(float));

    if (!scores)
        return -1;

    float scale = 1.0f / sqrtf((float)head_dim);

    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j < seq_len; j++) {
            float score = 0.0f;

            if (j > i) {
                score = -INFINITY;
            } else {
                for (int d = 0; d < head_dim; d++) {
                    score +=
                        Q[(size_t)i * head_dim + d] *
                        K[(size_t)j * head_dim + d];
                }

                score *= scale;
            }

            scores[(size_t)i * n + j] = score;
        }
    }

    for (int i = 0; i < seq_len; i++) {
        if (softmax(
            scores + (size_t)i * n,
            scores + (size_t)i * n, i + 1) != 0) {
                tt_dealloc(scores);
                return -1;
             }
    }

    for (int i = 0; i < seq_len; i++) {
        for (int d = 0; d < head_dim; d++) {
            float value = 0.0f;

            for (int j = 0; j <= i; j++) {
                value +=
                    scores[(size_t)i * n + j] *
                    V[(size_t)j * head_dim + d];
            }

            output[(size_t)i * head_dim + d] = value;
        }
    }

    tt_dealloc(scores);
    return 0;
}
