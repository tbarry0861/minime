
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "model_file.h"
#include "generation.h"
#include "tokenizer.h"

#define MAX_NEW_TOKENS 32
#define INPUT_SIZE 4096

int main(int argc, char **argv)
{
    const char *model_path =
        argc > 1 ? argv[1] : "model/weights.ttm";

    TTModelStorage storage = {0};

    if (ttm_load_file(model_path, &storage) != 0) {
        fprintf(stderr, "Could not load model: %s\n", model_path);
        return 1;
    }

#ifdef TEST
    // Test code VVVVV
    printf("\nVocabulary bias:\n");
    for (int i = 0; i < storage.model.vocab_size; i++) {
        printf("%d: %.6f\n", i, storage.model.vocab_bias[i]);
    }
#endif

    printf("Model configuration:\n");
    printf("  Vocabulary: %d\n", storage.model.vocab_size);
    printf("  Context:    %d\n", storage.model.max_seq_len);
    printf("  Embedding:  %d\n", storage.model.embed_dim);
    printf("  Heads:      %d\n", storage.model.num_heads);
    printf("  Hidden:     %d\n", storage.model.hidden_dim);
    printf("  Layers:     %d\n", storage.model.num_layers);

    int context_size = storage.model.max_seq_len;
    int token_capacity = context_size + MAX_NEW_TOKENS;

    int *tokens = malloc((size_t)token_capacity * sizeof(int));
    char *output = malloc((size_t)(token_capacity + 1));

    if (!tokens || !output) {
        fprintf(stderr, "Memory allocation failed\n");
        free(tokens);
        free(output);
        ttm_free(&storage);
        return 1;
    }

    char input[INPUT_SIZE];

    printf("Tiny Transformer loaded.\n");
    printf("Enter a prompt, or type quit.\n\n");

    for (;;) {
        printf("> ");
        fflush(stdout);

        if (!fgets(input, sizeof(input), stdin))
            break;

        input[strcspn(input, "\r\n")] = '\0';

        if (strcmp(input, "quit") == 0)
            break;

        int token_count = tokenizer_encode(
            input,
            tokens,
            (size_t)context_size
        );

        if (token_count <= 0) {
            fprintf(stderr, "Invalid or empty prompt.\n");
            continue;
        }

#ifdef TEST
        int prompt_token_count = token_count;
#endif
        if (generate_tokens(
                &storage.model,
                tokens,
                &token_count,
                token_capacity,
                MAX_NEW_TOKENS) != 0) {
            fprintf(stderr, "Generation failed.\n");
            continue;
        }

#ifdef TEST
        // test code VVVV
        fprintf(stderr, "\nGenerated token IDs:");
        for (int i = prompt_token_count; i < token_count; i++)
            fprintf(stderr, " %d", tokens[i]);
        fprintf(stderr, "\n");
#endif

        int decoded = tokenizer_decode(
            tokens,
            (size_t)token_count,
            output,
            (size_t)(token_capacity + 1)
        );

        if (decoded < 0) {
            fprintf(stderr, "Decoding failed.\n");
            continue;
        }

        printf("%s\n\n", output);
    }

    free(tokens);
    free(output);
    ttm_free(&storage);

    printf("Goodbye.\n");
    return 0;
}
