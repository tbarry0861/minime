#ifndef INFERENCE_H
#define INFERENCE_H

#include "model.h"

int inference_next_token(
    const TTModel *model,
    const int *token_ids,
    int seq_len,
    int *next_token_id
);

#endif