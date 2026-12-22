
// Forward pass
#include <stdint.h>
#include <limits.h>
#include <stdio.h>

#include "inference.h"
#include "embedding.h"
#include "tensor.h"
#include "transformer.h"
#include "sampling.h"
#include "tt_alloc.h"

int inference_next_token(
    const TTModel *model,
    const int *token_ids,
    int seq_len,
    int *next_token_id
)
{
    if (!model || !token_ids || !next_token_id)
        return -1;

    if (seq_len <= 0 ||
        seq_len > model->max_seq_len ||
        model->vocab_size <= 0 ||
        model->embed_dim <= 0 ||
        model->hidden_dim <= 0 ||
        model->num_heads <= 0 ||
        model->num_layers <= 0)
        return -1;

    /* Validate token IDs */
    for (int i = 0; i < seq_len; i++) {
        if (token_ids[i] < 0 ||
            token_ids[i] >= model->vocab_size)
            return -1;
    }

    if (!model->token_embeddings ||
        !model->position_embeddings ||
        !model->final_gamma ||
        !model->final_beta ||
        !model->vocab_weights)
        return -1;

    if (!model->WQ || !model->WK ||
        !model->WV || !model->WO ||
        !model->gamma1 || !model->beta1 ||
        !model->W1 || !model->W2 ||
        !model->gamma2 || !model->beta2)
        return -1;

    for (int i = 0; i < model->num_layers; i++) {
        if (!model->WQ[i] || !model->WK[i] ||
            !model->WV[i] || !model->WO[i] ||
            !model->gamma1[i] || !model->beta1[i] ||
            !model->W1[i] || !model->W2[i] ||
            !model->gamma2[i] || !model->beta2[i])
            return -1;
    }

    if (model->embed_dim % model->num_heads != 0)
        return -1;

    size_t seq = (size_t)seq_len;
    size_t dim = (size_t)model->embed_dim;
    size_t vocab = (size_t)model->vocab_size;

    if (seq > SIZE_MAX / dim ||
        seq * dim > SIZE_MAX / sizeof(float) ||
        seq * dim > INT_MAX ||
        seq > SIZE_MAX / vocab ||
        seq * vocab > SIZE_MAX / sizeof(float) ||
        seq * vocab > INT_MAX)
        return -1;

    size_t count = seq * dim;
    size_t logits_count = seq * vocab;

    float *x = tt_alloc(count * sizeof(float));
    float *scratch = tt_alloc(count * sizeof(float));
    float *logits = tt_alloc(logits_count * sizeof(float));

    if (!x || !scratch || !logits) {
        tt_dealloc(x);
        tt_dealloc(scratch);
        tt_dealloc(logits);
        return -1;
    }

    int status = -1;

    /* Token embeddings */
    if (token_embedding(
            token_ids, model->token_embeddings, x,
            seq_len, model->vocab_size, model->embed_dim) != 0)
        goto cleanup;

    /* Positional embeddings */
    if (add_positional_embedding(
            x, model->position_embeddings,
            seq_len, model->max_seq_len,
            model->embed_dim) != 0)
        goto cleanup;

    /* Transformer layers */
    for (int i = 0; i < model->num_layers; i++) {
        if (transformer_block(
                x,
                model->WQ[i], model->WK[i],
                model->WV[i], model->WO[i],
                model->gamma1[i], model->beta1[i],
                model->W1[i], model->b1 ? model->b1[i] : NULL,
                model->W2[i], model->b2 ? model->b2[i] : NULL,
                model->gamma2[i], model->beta2[i],
                scratch,
                seq_len, model->embed_dim,
                model->num_heads, model->hidden_dim) != 0)
            goto cleanup;

        /* Swap input and output buffers */
        float *tmp = x;
        x = scratch;
        scratch = tmp;
    }

    /* Final normalization */
    if(layer_norm(
        x, model->final_gamma, model->final_beta,
        x, seq_len, model->embed_dim) != 0)
            goto cleanup;

    /* Vocabulary logits */
    if (vocabulary_projection(
            x, model->vocab_weights, model->vocab_bias,
            logits, seq_len, model->embed_dim,
            model->vocab_size) != 0)
        goto cleanup;

#ifdef TEST
    // Test code VVVV
    fprintf(stderr, "LOGITS_BEGIN\n");

    for (int i = 0; i < model->vocab_size; i++) {
        fprintf(stderr, "LOGIT %d %.9g\n",
                i,
                logits[(seq - 1) * vocab + i]);
    }

    fprintf(stderr, "LOGITS_END\n");
#endif

    /* Select from the final sequence position */
    if (sample_greedy(
            logits + (seq - 1) * vocab,
            model->vocab_size,
            next_token_id) != 0)
        goto cleanup;

    status = 0;

cleanup:
    tt_dealloc(x);
    tt_dealloc(scratch);
    tt_dealloc(logits);

    return status;
}
