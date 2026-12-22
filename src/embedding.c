// Token and position representations

#include "embedding.h"
#include "tensor.h"

int token_embedding(
    const int *token_ids,
    const float *embedding_table,
    float *output,
    int seq_len,
    int vocab_size,
    int embed_dim
)
{
    if (!token_ids || !embedding_table || !output ||
        seq_len <= 0 || vocab_size <= 0 || embed_dim <= 0)
        return -1;

    for (int i = 0; i < seq_len; i++) {
        int id = token_ids[i];

        if (id < 0 || id >= vocab_size)
            return -1;

        for (int j = 0; j < embed_dim; j++) {
            output[i * embed_dim + j] =
                embedding_table[id * embed_dim + j];
        }
    }

    return 0;
}

int add_positional_embedding(
    float *token_vectors,
    const float *position_table,
    int seq_len,
    int max_seq_len,
    int embed_dim
)
{
    if (!token_vectors || !position_table ||
        seq_len <= 0 || max_seq_len <= 0 ||
        embed_dim <= 0 || seq_len > max_seq_len)
        return -1;

    for (int i = 0; i < seq_len; i++) {
        for (int j = 0; j < embed_dim; j++) {
            int index = i * embed_dim + j;

            token_vectors[index] +=
                position_table[index];
        }
    }

    return 0;
}

int vocabulary_projection(
    const float *input,
    const float *weights,
    const float *bias,
    float *logits,
    int seq_len,
    int embed_dim,
    int vocab_size
)
{
    if (!input || !weights || !logits ||
        seq_len <= 0 || embed_dim <= 0 || vocab_size <= 0)
        return -1;

    if (linear(
        input,
        weights,
        bias,
        logits,
        seq_len,
        embed_dim,
        vocab_size
    ) != 0)
        return -1;

    return 0;
}