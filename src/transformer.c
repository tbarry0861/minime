
// Transformer block execution
#include <stddef.h>
#include <stdint.h>
#include <limits.h>

#include "tensor.h"
#include "transformer.h"
#include "mha.h"
#include "tt_alloc.h"

int feed_forward(
    const float *input,
    const float *W1,
    const float *b1,
    const float *W2,
    const float *b2,
    float *output,
    int seq_len,
    int embed_dim,
    int hidden_dim
)
{
    if (!input || !W1 || !W2 || !output ||
        seq_len <= 0 || embed_dim <= 0 || hidden_dim <= 0)
        return -1;

    size_t rows = (size_t)seq_len;
    size_t cols = (size_t)hidden_dim;

    if (rows > SIZE_MAX / cols)
        return -1;

    size_t count = rows * cols;

    if (count > SIZE_MAX / sizeof(float) ||
        count > INT_MAX)
        return -1;

    float *hidden = tt_alloc(count * sizeof(float));
    if (!hidden || hidden == NULL) {
        return -1;
    }

    if(linear(input, W1, b1, hidden,
           seq_len, embed_dim, hidden_dim)!=0)
           return -1;

    if(gelu(hidden, (int)count)!=0)
        return -1;

    if(linear(hidden, W2, b2, output,
           seq_len, hidden_dim, embed_dim)!=0)
           return -1;

    tt_dealloc(hidden);
    return 0;
}

int transformer_block(
    const float *input,
    const float *WQ,
    const float *WK,
    const float *WV,
    const float *WO,
    const float *gamma1,
    const float *beta1,
    const float *W1,
    const float *b1,
    const float *W2,
    const float *b2,
    const float *gamma2,
    const float *beta2,
    float *output,
    int seq_len,
    int embed_dim,
    int num_heads,
    int hidden_dim
)
{
    int status = -1;

    if (!input || !WQ || !WK || !WV || !WO ||
        !gamma1 || !beta1 || !W1 || !W2 ||
        !gamma2 || !beta2 || !output ||
        seq_len <= 0 || embed_dim <= 0 ||
        hidden_dim <= 0 || num_heads <= 0 ||
        embed_dim % num_heads != 0)
        return status;

    size_t rows = (size_t)seq_len;
    size_t cols = (size_t)embed_dim;

    if (rows > SIZE_MAX / cols)
        return status;

    size_t count = rows * cols;

    if (count > SIZE_MAX / sizeof(float) ||
        count > INT_MAX)
        return status;

    size_t bytes = count * sizeof(float);

    float *attn = tt_alloc(bytes);
    float *norm1 = tt_alloc(bytes);
    float *ff = tt_alloc(bytes);


    if (attn == NULL || norm1==NULL ||ff == NULL)
        goto cleanup;

    /* Multi-head self-attention */
    if (multi_head_attention(
            input, WQ, WK, WV, WO, attn,
            seq_len, embed_dim, num_heads) != 0)
        goto cleanup;

    /* First residual connection and layer normalization */
    residual_add(input, attn, norm1, (int)count);

    if (layer_norm(
            norm1, gamma1, beta1, norm1,
            seq_len, embed_dim) !=0)
        goto cleanup;
        
    /* Feed-forward network */
    if (feed_forward(
            norm1, W1, b1, W2, b2, ff,
            seq_len, embed_dim, hidden_dim) != 0)
        goto cleanup;

    /* Second residual connection and layer normalization */
    residual_add(norm1, ff, output, (int)count);

    if (layer_norm(
        output, gamma2, beta2, output,
        seq_len, embed_dim) != 0)
            goto cleanup;

    status = 0;

cleanup:
    tt_dealloc(attn);
    tt_dealloc(norm1);
    tt_dealloc(ff);

    return status;
}
