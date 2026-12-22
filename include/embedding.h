#ifndef EMBEDDING_H
#define EMBEDDING_H

int token_embedding(
    const int *token_ids,
    const float *embedding_table,
    float *output,
    int seq_len,
    int vocab_size,
    int embed_dim
);

int add_positional_embedding(
    float *token_vectors,
    const float *position_table,
    int seq_len,
    int max_seq_len,
    int embed_dim
);

int vocabulary_projection(
    const float *input,
    const float *weights,
    const float *bias,
    float *logits,
    int seq_len,
    int embed_dim,
    int vocab_size
);
#endif