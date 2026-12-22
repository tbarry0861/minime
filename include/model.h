#ifndef MODEL_H
#define MODEL_H

typedef struct {
    int vocab_size;
    int max_seq_len;
    int embed_dim;
    int num_heads;
    int hidden_dim;
    int num_layers;

    /* Embedding weights */
    const float *token_embeddings;
    const float *position_embeddings;

    /* Per-layer weights; each array has num_layers entries */
    const float *const *WQ;
    const float *const *WK;
    const float *const *WV;
    const float *const *WO;

    const float *const *gamma1;
    const float *const *beta1;

    const float *const *W1;
    const float *const *b1;
    const float *const *W2;
    const float *const *b2;

    const float *const *gamma2;
    const float *const *beta2;

    /* Final normalization */
    const float *final_gamma;
    const float *final_beta;

    /* Vocabulary projection */
    const float *vocab_weights;
    const float *vocab_bias;

} TTModel;

#endif