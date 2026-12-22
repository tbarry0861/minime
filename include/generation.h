#ifndef GENERATION_H
#define GENERATION_H

#include "model.h"

int generate_tokens(
    const TTModel *model,
    int *token_ids,
    int *token_count,
    int token_capacity,
    int max_tokens
);

#endif