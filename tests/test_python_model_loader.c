#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "model_loader.h"

int main(void)
{
    const char *path = "model/python_test.ttm";

    FILE *file = fopen(path, "rb");
    if (!file) {
        perror("fopen");
        return 1;
    }

    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return 1;
    }

    long file_size = ftell(file);
    if (file_size <= 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return 1;
    }

    unsigned char *data = malloc((size_t)file_size);
    if (!data) {
        fclose(file);
        return 1;
    }

    if (fread(data, 1, (size_t)file_size, file) !=
        (size_t)file_size) {
        puts("FILE READ FAILED");
        free(data);
        fclose(file);
        return 1;
    }

    fclose(file);

    TTModelStorage storage = {0};

    if (ttm_load_memory(data, (size_t)file_size, &storage) != 0) {
        puts("PYTHON MODEL LOAD FAILED");
        free(data);
        return 1;
    }

    TTModel *m = &storage.model;

    if (m->vocab_size != 256 ||
        m->max_seq_len != 64 ||
        m->embed_dim != 64 ||
        m->num_heads != 4 ||
        m->hidden_dim != 256 ||
        m->num_layers != 2) {
        puts("MODEL DIMENSIONS FAILED");
        ttm_free(&storage);
        free(data);
        return 1;
    }

    if (!isfinite(m->token_embeddings[0]) ||
        !isfinite(m->position_embeddings[0]) ||
        !isfinite(m->WQ[0][0]) ||
        !isfinite(m->vocab_bias[0])) {
        puts("MODEL WEIGHT VALIDATION FAILED");
        ttm_free(&storage);
        free(data);
        return 1;
    }

    printf("PYTHON MODEL LOAD PASS\n");
    printf("Dimensions: vocab=%d context=%d embed=%d "
           "heads=%d hidden=%d layers=%d\n",
           m->vocab_size,
           m->max_seq_len,
           m->embed_dim,
           m->num_heads,
           m->hidden_dim,
           m->num_layers);

    ttm_free(&storage);
    free(data);

    return 0;
}
