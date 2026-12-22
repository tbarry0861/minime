
// Autoregressive generation loop
#include <stddef.h>
#include <string.h>
#include <stdint.h>

#include "generation.h"
#include "inference.h"
#include "tt_alloc.h"

int generate_tokens(
    const TTModel *model,
    int *token_ids,
    int *token_count,
    int token_capacity,
    int max_tokens
)
{
    if (!model || !token_ids || !token_count ||
        model->vocab_size <= 0 ||
        model->max_seq_len <= 0 ||
        token_capacity <= 0 ||
        *token_count <= 0 ||
        *token_count > token_capacity ||
        *token_count > model->max_seq_len ||
        max_tokens < 0 ||
        max_tokens > token_capacity - *token_count)
    return -1;

    /* Validate prompt token IDs. */
    for (int i = 0; i < *token_count; i++) {
        if (token_ids[i] < 0 ||
            token_ids[i] >= model->vocab_size)
            return -1;
    }

    if (max_tokens == 0)
        return 0;

    int capacity = model->max_seq_len;

    if ((size_t)capacity > SIZE_MAX / sizeof(int))
        return -1;

    int *context = tt_alloc((size_t)capacity * sizeof(int));

    if (!context)
        return -1;

    int count = *token_count;

    memcpy(context, token_ids, (size_t)count * sizeof(int));

    for (int step = 0; step < max_tokens; step++) {
        int next_token;

        if (inference_next_token(
                model, context, count, &next_token) != 0) {
            tt_dealloc(context);
            return -1;
        }

        if (next_token < 0 ||
            next_token >= model->vocab_size) {
            tt_dealloc(context);
            return -1;
        }

        if (count == capacity) {
            memmove(context, context + 1,
                    (size_t)(capacity - 1) * sizeof(int));
            count--;
        }

        context[count++] = next_token;
        token_ids[(*token_count)++] = next_token;
    }

    tt_dealloc(context);
    return 0;
}
