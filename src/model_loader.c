
//Model construction and file loading
#include <stdint.h>
#include <string.h>
#include <limits.h>
#include <float.h>
#include <math.h>

#include "model_loader.h"
#include "model_format.h"
#include "tt_alloc.h"

static int checked_add(size_t a, size_t b, size_t *result)
{
    if (a > SIZE_MAX - b)
        return -1;

    *result = a + b;
    return 0;
}

static int checked_mul(size_t a, size_t b, size_t *result)
{
    if (b != 0 && a > SIZE_MAX / b)
        return -1;

    *result = a * b;
    return 0;
}

static uint32_t read_u32_le(const unsigned char *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static int append_count(size_t *total, size_t count)
{
    return checked_add(*total, count, total);
}

static int add_matrix_count(
    size_t *total,
    size_t rows,
    size_t cols
)
{
    size_t count;

    if (checked_mul(rows, cols, &count) != 0)
        return -1;

    return append_count(total, count);
}

static void decode_floats(
    const unsigned char *source,
    float *destination,
    size_t count
)
{
    for (size_t i = 0; i < count; i++) {
        uint32_t bits = read_u32_le(source + i * 4);
        memcpy(&destination[i], &bits, sizeof(bits));
    }
}

static int validate_weights(const float *weights, size_t count)
{
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(weights[i]))
            return -1;
    }

    return 0;
}

void ttm_free(TTModelStorage *storage)
{
    if (!storage)
        return;

    tt_dealloc(storage->weights);

    tt_dealloc(storage->WQ);
    tt_dealloc(storage->WK);
    tt_dealloc(storage->WV);
    tt_dealloc(storage->WO);

    tt_dealloc(storage->gamma1);
    tt_dealloc(storage->beta1);

    tt_dealloc(storage->W1);
    tt_dealloc(storage->b1);
    tt_dealloc(storage->W2);
    tt_dealloc(storage->b2);

    tt_dealloc(storage->gamma2);
    tt_dealloc(storage->beta2);

    memset(storage, 0, sizeof(*storage));
}

int ttm_load_memory(
    const unsigned char *data,
    size_t length,
    TTModelStorage *storage
)
{
    if (!data || !storage)
        return -1;

    /* Initialize storage before any operation that can fail. */
    memset(storage, 0, sizeof(*storage));

    /* Require IEEE-754 binary32 floats. */
    if (sizeof(float) != 4 ||
        FLT_RADIX != 2 ||
        FLT_MANT_DIG != 24 ||
        FLT_MAX_EXP != 128)
        return -1;

    TTMHeader h;

    if (ttm_parse_header(data, length, &h) != 0)
        return -1;

    if (h.vocab_size > INT_MAX ||
        h.max_seq_len > INT_MAX ||
        h.embed_dim > INT_MAX ||
        h.num_heads > INT_MAX ||
        h.hidden_dim > INT_MAX ||
        h.num_layers > INT_MAX)
        return -1;

    size_t V = h.vocab_size;
    size_t S = h.max_seq_len;
    size_t E = h.embed_dim;
    size_t H = h.hidden_dim;
    size_t L = h.num_layers;

    size_t total = 0;
    size_t layer_count = 0;

    /* Token and position embeddings. */
    if (add_matrix_count(&total, V, E) != 0 ||
        add_matrix_count(&total, S, E) != 0)
        return -1;

    /* Per-layer attention matrices: WQ, WK, WV, WO. */
    if (add_matrix_count(&layer_count, E, E) != 0)
        return -1;

    if (checked_mul(layer_count, 4, &layer_count) != 0)
        return -1;

    /* First layer normalization: gamma1, beta1. */
    if (append_count(&layer_count, E) != 0 ||
        append_count(&layer_count, E) != 0)
        return -1;

    /* Feed-forward weights and biases. */
    if (add_matrix_count(&layer_count, E, H) != 0 ||
        append_count(&layer_count, H) != 0 ||
        add_matrix_count(&layer_count, H, E) != 0 ||
        append_count(&layer_count, E) != 0)
        return -1;

    /* Second layer normalization: gamma2, beta2. */
    if (append_count(&layer_count, E) != 0 ||
        append_count(&layer_count, E) != 0)
        return -1;

    size_t all_layers;

    if (checked_mul(layer_count, L, &all_layers) != 0 ||
        append_count(&total, all_layers) != 0)
        return -1;

    /* Final normalization: gamma and beta. */
    if (append_count(&total, E) != 0 ||
        append_count(&total, E) != 0)
        return -1;

    /* Vocabulary projection. */
    if (add_matrix_count(&total, E, V) != 0 ||
        append_count(&total, V) != 0)
        return -1;

    size_t payload_bytes;

    if (checked_mul(total, 4, &payload_bytes) != 0)
        return -1;

    size_t expected_length;

    if (checked_add(
            TTM_HEADER_SIZE,
            payload_bytes,
            &expected_length) != 0)
        return -1;

    if (length != expected_length)
        return -1;

    /* Calculate allocation sizes. */
    size_t weight_bytes;
    size_t pointer_bytes;

    if (checked_mul(total, sizeof(float), &weight_bytes) != 0 ||
        checked_mul(L, sizeof(float *), &pointer_bytes) != 0)
        return -1;

    /* Allocate contiguous weight storage. */
    storage->weights = tt_alloc(weight_bytes);

    if (!storage->weights)
        goto fail;

    /* Allocate per-layer pointer arrays. */
    #define ALLOC_LAYER_ARRAY(name)                  \
        storage->name = tt_alloc(pointer_bytes);     \
        if (!storage->name) goto fail;                \
        memset(storage->name, 0, pointer_bytes)

    ALLOC_LAYER_ARRAY(WQ);
    ALLOC_LAYER_ARRAY(WK);
    ALLOC_LAYER_ARRAY(WV);
    ALLOC_LAYER_ARRAY(WO);

    ALLOC_LAYER_ARRAY(gamma1);
    ALLOC_LAYER_ARRAY(beta1);

    ALLOC_LAYER_ARRAY(W1);
    ALLOC_LAYER_ARRAY(b1);
    ALLOC_LAYER_ARRAY(W2);
    ALLOC_LAYER_ARRAY(b2);

    ALLOC_LAYER_ARRAY(gamma2);
    ALLOC_LAYER_ARRAY(beta2);

    #undef ALLOC_LAYER_ARRAY

    /* Decode little-endian FP32 payload. */
    decode_floats(
        data + TTM_HEADER_SIZE,
        storage->weights,
        total
    );

    if (validate_weights(storage->weights, total) != 0)
        goto fail;

    float *cursor = storage->weights;

    #define TAKE(count) do { cursor += (count); } while (0)

    TTModel *m = &storage->model;

    m->vocab_size = (int)V;
    m->max_seq_len = (int)S;
    m->embed_dim = (int)E;
    m->num_heads = (int)h.num_heads;
    m->hidden_dim = (int)H;
    m->num_layers = (int)L;

    m->token_embeddings = cursor;
    TAKE(V * E);

    m->position_embeddings = cursor;
    TAKE(S * E);

    for (size_t i = 0; i < L; i++) {
        storage->WQ[i] = cursor;
        TAKE(E * E);

        storage->WK[i] = cursor;
        TAKE(E * E);

        storage->WV[i] = cursor;
        TAKE(E * E);

        storage->WO[i] = cursor;
        TAKE(E * E);

        storage->gamma1[i] = cursor;
        TAKE(E);

        storage->beta1[i] = cursor;
        TAKE(E);

        storage->W1[i] = cursor;
        TAKE(E * H);

        storage->b1[i] = cursor;
        TAKE(H);

        storage->W2[i] = cursor;
        TAKE(H * E);

        storage->b2[i] = cursor;
        TAKE(E);

        storage->gamma2[i] = cursor;
        TAKE(E);

        storage->beta2[i] = cursor;
        TAKE(E);
    }

    m->final_gamma = cursor;
    TAKE(E);

    m->final_beta = cursor;
    TAKE(E);

    m->vocab_weights = cursor;
    TAKE(E * V);

    m->vocab_bias = cursor;
    TAKE(V);

    #undef TAKE

    /* Attach per-layer pointers to the model. */
    m->WQ = storage->WQ;
    m->WK = storage->WK;
    m->WV = storage->WV;
    m->WO = storage->WO;

    m->gamma1 = storage->gamma1;
    m->beta1 = storage->beta1;

    m->W1 = storage->W1;
    m->b1 = storage->b1;
    m->W2 = storage->W2;
    m->b2 = storage->b2;

    m->gamma2 = storage->gamma2;
    m->beta2 = storage->beta2;

    return 0;

fail:
    ttm_free(storage);
    return -1;
}
