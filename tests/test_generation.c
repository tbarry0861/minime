
#include <stdio.h>

#include "model_file.h"
#include "generation.h"
#include "tokenizer.h"

int main(void)
{
    TTModelStorage storage = {0};

    if (ttm_load_file("model/weights.ttm", &storage) != 0) {
        fprintf(stderr, "model load failed\n");
        return 1;
    }

    int tokens[10] = {72, 105};
    int token_count = 2;
        int token_capacity = (int)(sizeof(tokens) / sizeof(tokens[0]));

     if (generate_tokens(
        &storage.model,
        tokens,
        &token_count,
        token_capacity,
        8) != 0) {
        fprintf(stderr, "generation failed\n");
        ttm_free(&storage);
        return 1;
    }
    
    char output[32];

    int decoded = tokenizer_decode(
        tokens,
        (size_t)token_count,
        output,
        sizeof(output)
    );

    if (decoded < 0) {
        fprintf(stderr, "decode failed\n");
        ttm_free(&storage);
        return 1;
    }

    printf("GENERATION PASS\n");
    printf("Token count: %d\n", token_count);
    printf("Generated text: %s\n", output);

    ttm_free(&storage);
    return 0;
}
