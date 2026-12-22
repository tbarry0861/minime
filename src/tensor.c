
// Matrix operations, linear layers, normalization, GELU


#include <stddef.h>
#include <math.h>
#include <limits.h>

int matmul(
    const float *A,
    const float *B,
    float *C,
    int M,
    int N,
    int K
)
{

    if (!A || !B || !C ||
        M <= 0 || N <= 0 || K <= 0)
        return -1;

    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;

            for (int k = 0; k < K; k++) {
                sum += A[i * K + k] *
                       B[k * N + j];
            }

            C[i * N + j] = sum;
        }
    }
    return 0;
}

int matvec(
    const float *A,
    const float *x,
    float *y,
    int M,
    int N
)
{
    if (!A || !x || !y || M <= 0 || N <= 0)
        return -1;

    if ((size_t)M > (size_t)INT_MAX / (size_t)N)
        return -1;

    for (int i = 0; i < M; i++) {
        float sum = 0.0f;

        for (int j = 0; j < N; j++) {
            size_t index = (size_t)i * (size_t)N + (size_t)j;

            if (!isfinite(A[index]) || !isfinite(x[j]))
                return -1;

            sum += A[index] * x[j];

            if (!isfinite(sum))
                return -1;
        }

        y[i] = sum;
    }

    return 0;
}

void vec_add(
    const float *a,
    const float *b,
    float *out,
    int n
)
{
    for (int i = 0; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

void vec_scale(
    float *a,
    float scale,
    int n
)
{
    for (int i = 0; i < n; i++) {
        a[i] *= scale;
    }
}


int softmax(
    const float *input,
    float *output,
    int n
)
{
    if (!input || !output || n <= 0) {
        return -1;
    }

    float max = input[0];
    float sum = 0.0f;

    if (!isfinite(max)) {
        return -1;
    }

    for (int i = 1; i < n; i++) {
        if (!isfinite(input[i])) {
            return -1;
        }

        if (input[i] > max) {
            max = input[i];
        }
    }

    for (int i = 0; i < n; i++) {
        output[i] = expf(input[i] - max);
        sum += output[i];
    }

    if (!isfinite(sum) || sum <= 0.0f) {
        return -1;
    }

    for (int i = 0; i < n; i++) {
        output[i] /= sum;
    }

    return 0;
}

int linear(
    const float *X,
    const float *W,
    const float *bias,
    float *Y,
    int seq_len,
    int in_dim,
    int out_dim
)
{
    /* Y = X * W */

    if (!X || !W || !Y ||
        seq_len <= 0 || in_dim <= 0 || out_dim <= 0)
        return -1;

    if(matmul(
        X,
        W,
        Y,
        seq_len,
        out_dim,
        in_dim
    ) != 0)
        return -1;

    /* Y = Y + bias */

    if (bias != NULL) {
        for (int i = 0; i < seq_len; i++) {
            for (int j = 0; j < out_dim; j++) {
                Y[i * out_dim + j] += bias[j];
            }
        }
    }
    return 0;
}

int layer_norm(
    const float *input,
    const float *gamma,
    const float *beta,
    float *output,
    int seq_len,
    int embed_dim
)
{
    if (!input || !gamma || !beta || !output ||
        seq_len <= 0 || embed_dim <= 0)
        return -1;

    if ((size_t)seq_len > (size_t)INT_MAX / (size_t)embed_dim)
        return -1;

    const float epsilon = 1e-5f;

    for (int j = 0; j < embed_dim; j++) {
        if (!isfinite(gamma[j]) || !isfinite(beta[j]))
            return -1;
    }

    for (int i = 0; i < seq_len; i++) {
        const float *x = input + (size_t)i * embed_dim;
        float *y = output + (size_t)i * embed_dim;

        float mean = 0.0f;

        for (int j = 0; j < embed_dim; j++) {
            if (!isfinite(x[j]))
                return -1;

            mean += x[j];
        }

        mean /= embed_dim;

        if (!isfinite(mean))
            return -1;

        float variance = 0.0f;

        for (int j = 0; j < embed_dim; j++) {
            float diff = x[j] - mean;
            variance += diff * diff;
        }

        variance /= embed_dim;

        if (!isfinite(variance) || variance < 0.0f)
            return -1;

        float inv_std = 1.0f / sqrtf(variance + epsilon);

        if (!isfinite(inv_std))
            return -1;

        for (int j = 0; j < embed_dim; j++) {
            float value =
                gamma[j] * (x[j] - mean) * inv_std + beta[j];

            if (!isfinite(value))
                return -1;

            y[j] = value;
        }
    }

    return 0;
}


int residual_add(
    const float *input,
    const float *transformed,
    float *output,
    int n
)
{
    if (!input || !transformed || !output || n <= 0)
        return -1;

    /* Pass 1: validate all inputs and results. */
    for (int i = 0; i < n; i++) {
        if (!isfinite(input[i]) ||
            !isfinite(transformed[i]))
            return -1;

        float value = input[i] + transformed[i];

        if (!isfinite(value))
            return -1;
    }

    /* Pass 2: commit results only after validation succeeds. */
    for (int i = 0; i < n; i++)
        output[i] = input[i] + transformed[i];

    return 0;
}


int gelu(float *input, int n)
{
    const float sqrt_2_over_pi = 0.7978845608f;

    if (!input || n <= 0)
        return -1;

    for (int i = 0; i < n; i++) {
        if (!isfinite(input[i]))
            return -1;
    }

    for (int i = 0; i < n; i++) {
        float x = input[i];

        float inner = sqrt_2_over_pi *
            (x + 0.044715f * x * x * x);

        float result = 0.5f * x *
            (1.0f + tanhf(inner));

        if (!isfinite(result))
            return -1;

        input[i] = result;
    }

    return 0;
}
