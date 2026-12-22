#include <stdio.h>
#include <string.h>

#include "tokenizer.h"

int main(void)
{
    const char *original = "Hello, Transformer!";

    int token_ids[64] = {0};
    char decoded[64] = {0};

    int encoded_count = tokenizer_encode(
        original,
        token_ids,
        64
    );

    if (encoded_count < 0) {
        puts("TOKENIZER ENCODE FAILED");
        return 1;
    }

    int decoded_count = tokenizer_decode(
        token_ids,
        (size_t)encoded_count,
        decoded,
        sizeof(decoded)
    );

    if (decoded_count != encoded_count) {
        puts("TOKENIZER DECODE FAILED");
        return 1;
    }

    if (strcmp(original, decoded) != 0) {
        puts("TOKENIZER ROUNDTRIP FAILED");
        return 1;
    }

    printf("Original: %s\n", original);
    printf("Encoded tokens: %d\n", encoded_count);
    printf("Decoded: %s\n", decoded);

    puts("TOKENIZER PASS");

    return 0;
}