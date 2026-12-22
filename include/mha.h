
#ifndef MHA_H
#define MHA_H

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
);

#endif
