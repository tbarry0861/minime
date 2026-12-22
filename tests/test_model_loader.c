#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "model_loader.h"
#include "model_format.h"

static void write_u32_le(unsigned char *p, uint32_t value)
{
    p[0] = (unsigned char)value;
    p[1] = (unsigned char)(value >> 8);
    p[2] = (unsigned char)(value >> 16);
    p[3] = (unsigned char)(value >> 24);
}

int main(void)
{
    /*
     * Tiny model:
     * vocab=2, context=2, embed=2,
     * heads=1, hidden=2, layers=1.
     *
     * Payload contains 54 floats.
     */
    const size_t float_count = 54;
    const size_t file_size = TTM_HEADER_SIZE + float_count * 4;

    unsigned char *data = calloc(file_size, 1);

    if (!data) {
        puts("TEST ALLOCATION FAILED");
        return 1;
    }

    memcpy(data, TTM_MAGIC, 4);

    write_u32_le(data + 4, TTM_VERSION);
    write_u32_le(data + 8, TTM_HEADER_SIZE);
    write_u32_le(data + 12, 2);
    write_u32_le(data + 16, 2);
    write_u32_le(data + 20, 2);
    write_u32_le(data + 24, 1);
    write_u32_le(data + 28, 2);
    write_u32_le(data + 32, 1);

    /* Populate payload with recognizable FP32 values. */
    for (size_t i = 0; i < float_count; i++) {
        float value = (float)(i + 1);
        uint32_t bits;

        memcpy(&bits, &value, sizeof(bits));

        write_u32_le(
            data + TTM_HEADER_SIZE + i * 4,
            bits
        );
    }

    TTModelStorage storage = {0};

    if (ttm_load_memory(data, file_size, &storage) != 0) {
        puts("MODEL LOAD FAILED");
        free(data);
        return 1;
    }

    TTModel *m = &storage.model;

    if (m->vocab_size != 2 ||
        m->embed_dim != 2 ||
        m->num_layers != 1) {
        puts("MODEL DIMENSIONS FAILED");
        ttm_free(&storage);
        free(data);
        return 1;
    }

    if (m->token_embeddings[0] != 1.0f ||
        m->position_embeddings[0] != 5.0f ||
        m->WQ[0][0] != 9.0f ||
        m->vocab_bias[0] != 53.0f) {
        puts("MODEL WEIGHT VALUES FAILED");
        ttm_free(&storage);
        free(data);
        return 1;
    }

    puts("MODEL LOADER PASS");

    ttm_free(&storage);
    free(data);

    return 0;
}