#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <limits.h>

#include "model_loader.h"
#include "inference.h"

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s model.ttm token1 [token2 ...]\n", argv[0]);
        return 1;
    }

    int seq_len = argc - 2;
    int *tokens = calloc((size_t)seq_len, sizeof(int));

    if (!tokens)
        return 1;

    for (int i = 0; i < seq_len; i++) {
        char *end;
        errno = 0;

        long value = strtol(argv[i + 2], &end, 10);

        if (errno || *end != '\0' || value < 0 || value > 255) {
            fprintf(stderr, "Invalid token: %s\n", argv[i + 2]);
            free(tokens);
            return 1;
        }

        tokens[i] = (int)value;
    }

    FILE *file = fopen(argv[1], "rb");
    
    if (!file) {
        perror("fopen");
        free(tokens);
        return 1;
    }

    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        free(tokens);
        return 1;
    }

    long size = ftell(file);

    if (size <= 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        free(tokens);
        return 1;
    }

    unsigned char *data = malloc((size_t)size);

    if (!data) {
        fclose(file);
        free(tokens);
        return 1;
    }

    if (fread(data, 1, (size_t)size, file) != (size_t)size) {
        free(data);
        fclose(file);
        free(tokens);
        return 1;
    }

    fclose(file);

    TTModelStorage storage = {0};

    if (ttm_load_memory(data, (size_t)size, &storage) != 0) {
        puts("MODEL LOAD FAIL");
        free(data);
        free(tokens);
        return 1;
    }

    int next_token = -1;

    int status = inference_next_token(
        &storage.model,
        tokens,
        seq_len,
        &next_token
    );

    if (status != 0) {
        puts("INFERENCE FAIL");
        ttm_free(&storage);
        free(data);
        free(tokens);
        return 1;
    }

    printf("C NEXT TOKEN: %d\n", next_token);

    ttm_free(&storage);
    free(data);
    free(tokens);

    return 0;
}