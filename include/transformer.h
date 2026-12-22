#include "attention.h"
#include "mha.h"
#include <stdint.h>

#ifndef TRANSFORMER_H
#define TRANSFORMER_H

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
);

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
);

#endif