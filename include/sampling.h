#ifndef SAMPLING_H
#define SAMPLING_H

int sample_greedy(
    const float *logits,
    int vocab_size,
    int *token_id
);

#endif