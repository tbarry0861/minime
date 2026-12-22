
#ifndef TENSOR_H
#define TENSOR_H

int matmul(
    const float *A,
    const float *B,
    float *C,
    int M,
    int N,
    int K
);

int matvec(
    const float *A,
    const float *x,
    float *y,
    int M,
    int N
);

int vec_add(
    const float *a,
    const float *b,
    float *out,
    int n
);

int vec_scale(
    float *a,
    float scale,
    int n
);

int softmax(
    const float *input,
    float *output,
    int n
);

int linear(
    const float *X,
    const float *W,
    const float *bias,
    float *Y,
    int seq_len,
    int in_dim,
    int out_dim
);

#endif

int layer_norm(
    const float *input,
    const float *gamma,
    const float *beta,
    float *output,
    int seq_len,
    int embed_dim
);

int gelu(
    float *input, 
    int n
);

void residual_add(
    const float *input,
    const float *transformed,
    float *output,
    int n
);