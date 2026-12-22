
#include <stdio.h>
#include <stdlib.h>

#include "model_file.h"
#include "generation.h"
#include "tokenizer.h"

#define MAX_NEW_TOKENS 8
#define REPEAT_COUNT 100
#define PROMPT "Hello"

int main(void)
{
    TTModelStorage storage = {0};
    int *tokens = NULL;
    char *output = NULL;
    int result = 1;

    /* Load model */
    if (ttm_load_file("model/weights.ttm", &storage) != 0) {
        fprintf(stderr, "FAIL: model loading\n");
        goto cleanup;
    }

    printf("Model loaded: vocab=%d context=%d embed=%d layers=%d\n",
           storage.model.vocab_size,
           storage.model.max_seq_len,
           storage.model.embed_dim,
           storage.model.num_layers);

    int context_size = storage.model.max_seq_len;
    int capacity = context_size + MAX_NEW_TOKENS;

    /* Allocate test buffers */
    tokens = malloc((size_t)capacity * sizeof(int));
    output = malloc((size_t)capacity + 1);

    if (!tokens || !output) {
        fprintf(stderr, "FAIL: allocation\n");
        goto cleanup;
    }

    int prompt_length = (int)(sizeof(PROMPT) - 1);

    /* Repeated generation */
    for (int run = 0; run < REPEAT_COUNT; run++) {
        int count = tokenizer_encode(
            PROMPT,
            tokens,
            (size_t)context_size
        );

        if (count != prompt_length) {
            fprintf(stderr,
                    "FAIL: tokenization at run %d\n", run);
            goto cleanup;
        }

        int original_count = count;

        if (generate_tokens(
                &storage.model,
                tokens,
                &count,
                capacity,
                MAX_NEW_TOKENS) != 0) {
            fprintf(stderr,
                    "FAIL: generation at run %d\n", run);
            goto cleanup;
        }

        if (count != original_count + MAX_NEW_TOKENS) {
            fprintf(stderr,
                    "FAIL: token count at run %d\n", run);
            goto cleanup;
        }

        /* Validate every generated token */
        for (int i = 0; i < count; i++) {
            if (tokens[i] < 0 ||
                tokens[i] >= storage.model.vocab_size) {
                fprintf(stderr,
                        "FAIL: invalid token ID at run %d, index %d\n",
                        run, i);
                goto cleanup;
            }
        }

        /* Decode the final run */
        if (run == REPEAT_COUNT - 1) {
            if (tokenizer_decode(
                    tokens,
                    (size_t)count,
                    output,
                    (size_t)capacity + 1) < 0) {
                fprintf(stderr, "FAIL: decoding\n");
                goto cleanup;
            }
        }
    }

    printf("Prompt: %s\n", PROMPT);
    printf("Generated token count: %d\n", MAX_NEW_TOKENS);
    printf("Output: %s\n", output);
    printf("%d repeated generations PASS\n", REPEAT_COUNT);

    result = 0;

cleanup:
    free(tokens);
    free(output);
    ttm_free(&storage);

    return result;
}
