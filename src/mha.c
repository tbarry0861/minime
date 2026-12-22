
// Multiple attention heads
#include <stddef.h>
#include <stdint.h>
#include <limits.h>

#include "tensor.h"
#include "attention.h"
#include "mha.h"
#include "tt_alloc.h"

int multi_head_attention(
    const float *X,
    const float *WQ,
    const float *WK,
    const float *WV,
    const float *WO,
    float *output,
    int seq_len,
    int embed_dim,
    int num_heads
)
{
    if (!X || !WQ || !WK || !WV || !WO || !output ||
        seq_len <= 0 || embed_dim <= 0 ||
        num_heads <= 0 || embed_dim % num_heads != 0)
        return -1;

    size_t seq = (size_t)seq_len;
    size_t dim = (size_t)embed_dim;
    size_t head_dim = dim / (size_t)num_heads;

    if (seq > SIZE_MAX / dim ||
        seq * dim > SIZE_MAX / sizeof(float) ||
        seq > SIZE_MAX / head_dim ||
        seq * head_dim > SIZE_MAX / sizeof(float) ||
        seq * dim > INT_MAX ||
        seq * head_dim > INT_MAX)
        return -1;

    size_t matrix_size = seq * dim;
    size_t head_size = seq * head_dim;

    float *Q = NULL;
    float *K = NULL;
    float *V = NULL;
    float *concat = NULL;
    float *qh = NULL;
    float *kh = NULL;
    float *vh = NULL;
    float *oh = NULL;

    int status = -1;

    Q = tt_alloc(matrix_size * sizeof(float));
    K = tt_alloc(matrix_size * sizeof(float));
    V = tt_alloc(matrix_size * sizeof(float));
    concat = tt_alloc(matrix_size * sizeof(float));

    qh = tt_alloc(head_size * sizeof(float));
    kh = tt_alloc(head_size * sizeof(float));
    vh = tt_alloc(head_size * sizeof(float));
    oh = tt_alloc(head_size * sizeof(float));

    if (Q==NULL || K==NULL || V ==NULL|| concat==NULL ||
        qh==NULL || kh==NULL || vh==NULL || oh==NULL)
        goto cleanup;

    if(linear(X, WQ, NULL, Q, seq_len, embed_dim, embed_dim) != 0) goto cleanup;
    if(linear(X, WK, NULL, K, seq_len, embed_dim, embed_dim) != 0) goto cleanup;
    if(linear(X, WV, NULL, V, seq_len, embed_dim, embed_dim) != 0) goto cleanup;

    for (int h = 0; h < num_heads; h++) {

        for (int i = 0; i < seq_len; i++) {
            for (int d = 0; d < (int)head_dim; d++) {

                int src = i * embed_dim +
                          h * (int)head_dim + d;

                int dst = i * (int)head_dim + d;

                qh[dst] = Q[src];
                kh[dst] = K[src];
                vh[dst] = V[src];
            }
        }

        if (attention(qh, kh, vh, oh,
                      seq_len, (int)head_dim) != 0)
            goto cleanup;

        for (int i = 0; i < seq_len; i++) {
            for (int d = 0; d < (int)head_dim; d++) {

                int dst = i * embed_dim +
                          h * (int)head_dim + d;

                concat[dst] = oh[i * (int)head_dim + d];
            }
        }
    }

    if(linear(concat, WO, NULL, output, seq_len, embed_dim, embed_dim) != 0) {
        status = -1;
        goto cleanup;
    }   

    status = 0;

cleanup:
    tt_dealloc(Q);
    tt_dealloc(K);
    tt_dealloc(V);
    tt_dealloc(concat);
    tt_dealloc(qh);
    tt_dealloc(kh);
    tt_dealloc(vh);
    tt_dealloc(oh);

    return status;
}
