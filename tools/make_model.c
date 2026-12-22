
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "model_format.h"

static int write_u32_le(FILE *f, uint32_t value)
{
    unsigned char b[4] = {
        (unsigned char)value,
        (unsigned char)(value >> 8),
        (unsigned char)(value >> 16),
        (unsigned char)(value >> 24)
    };

    return fwrite(b, 1, 4, f) == 4 ? 0 : -1;
}

static int write_float_le(FILE *f, float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return write_u32_le(f, bits);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s output.ttm\n", argv[0]);
        return 1;
    }

    const uint32_t V = 256;
    const uint32_t S = 64;
    const uint32_t E = 64;
    const uint32_t H = 256;
    const uint32_t HEADS = 4;
    const uint32_t LAYERS = 2;

    FILE *f = fopen(argv[1], "wb");

    if (!f) {
        perror("fopen");
        return 1;
    }

    int failed = 0;

    failed |= fwrite(TTM_MAGIC, 1, 4, f) != 4;
    failed |= write_u32_le(f, TTM_VERSION) != 0;
    failed |= write_u32_le(f, TTM_HEADER_SIZE) != 0;

    failed |= write_u32_le(f, V) != 0;
    failed |= write_u32_le(f, S) != 0;
    failed |= write_u32_le(f, E) != 0;
    failed |= write_u32_le(f, HEADS) != 0;
    failed |= write_u32_le(f, H) != 0;
    failed |= write_u32_le(f, LAYERS) != 0;

    if (failed) {
        fprintf(stderr, "header write failed\n");
        fclose(f);
        remove(argv[1]);
        return 1;
    }

    /*
     * Payload order must match model_loader.c.
     * These are deterministic synthetic weights, not trained weights.
     */
    size_t Vn = V;
    size_t Sn = S;
    size_t En = E;
    size_t Hn = H;

    size_t total =
        Vn * En +
        Sn * En +
        LAYERS * (
            4 * En * En +
            2 * En +
            En * Hn +
            Hn +
            Hn * En +
            En +
            2 * En
        ) +
        2 * En +
        En * Vn +
        Vn;

    for (size_t i = 0; i < total; i++) {
        float value = 0.001f * (float)((int)(i % 17) - 8);

        if (write_float_le(f, value) != 0) {
            fprintf(stderr, "payload write failed\n");
            fclose(f);
            remove(argv[1]);
            return 1;
        }
    }

    if (fclose(f) != 0) {
        perror("fclose");
        remove(argv[1]);
        return 1;
    }

    printf("Created %s (%zu floats)\n", argv[1], total);
    return 0;
}
