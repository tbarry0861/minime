#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stddef.h>

int tokenizer_encode(
    const char *text,
    int *token_ids,
    size_t capacity
);

int tokenizer_decode(
    const int *token_ids,
    size_t token_count,
    char *output,
    size_t output_capacity
);

#endif