
#ifndef ATTENTION_H
#define ATTENTION_H

int attention(
    const float *Q,
    const float *K,
    const float *V,
    float *output,
    int seq_len,
    int head_dim
);

#endif

