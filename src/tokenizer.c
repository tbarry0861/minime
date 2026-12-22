
// Byte encoding and decoding
#include <stddef.h>
#include "tokenizer.h"

int tokenizer_encode(
    const char *text,
    int *token_ids,
    size_t capacity
)
{
    if (!text || (!token_ids && capacity > 0))
        return -1;

    size_t length = 0;

    while (text[length] != '\0')
        length++;

    if (length > capacity || length > 2147483647U)
        return -1;

    for (size_t i = 0; i < length; i++) {
        token_ids[i] = (unsigned char)text[i];
    }

    return (int)length;
}

int tokenizer_decode(
    const int *token_ids,
    size_t token_count,
    char *output,
    size_t output_capacity
)
{
    if (!output || (!token_ids && token_count > 0))
        return -1;

    if (token_count >= output_capacity ||
        token_count > 2147483647U)
        return -1;

    for (size_t i = 0; i < token_count; i++) {
        if (token_ids[i] < 0 || token_ids[i] > 255)
            return -1;

        output[i] = (char)(unsigned char)token_ids[i];
    }

    output[token_count] = '\0';

    return (int)token_count;
}
