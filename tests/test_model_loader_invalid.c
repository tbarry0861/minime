
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "model_format.h"
#include "model_loader.h"

#define FLOAT_COUNT 54
#define FILE_SIZE (TTM_HEADER_SIZE + FLOAT_COUNT * 4)

static void write_u32_le(unsigned char *p, uint32_t value)
{
    p[0] = (unsigned char)value;
    p[1] = (unsigned char)(value >> 8);
    p[2] = (unsigned char)(value >> 16);
    p[3] = (unsigned char)(value >> 24);
}

static void make_valid_file(unsigned char *data)
{
    memcpy(data, TTM_MAGIC, 4);

    write_u32_le(data + 4, TTM_VERSION);
    write_u32_le(data + 8, TTM_HEADER_SIZE);

    write_u32_le(data + 12, 2);  /* vocab */
    write_u32_le(data + 16, 2);  /* context */
    write_u32_le(data + 20, 2);  /* embedding */
    write_u32_le(data + 24, 1);  /* heads */
    write_u32_le(data + 28, 2);  /* hidden */
    write_u32_le(data + 32, 1);  /* layers */

    memset(data + TTM_HEADER_SIZE, 0, FLOAT_COUNT * 4);
}

static int expect_rejection(
    const char *name,
    const unsigned char *data,
    size_t length)
{
    TTModelStorage storage = {0};

    int result = ttm_load_memory(data, length, &storage);

    if (result == 0) {
        printf("FAIL: %s was accepted\n", name);
        ttm_free(&storage);
        return -1;
    }

    ttm_free(&storage);
    printf("PASS: rejected %s\n", name);
    return 0;
}

int main(void)
{
    unsigned char *data = malloc(FILE_SIZE);

    if (!data) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }

    make_valid_file(data);

    int failures = 0;

    /* Truncated header. */
    failures += expect_rejection(
        "truncated header", data, 12) != 0;

    /* Invalid magic signature. */
    data[0] = 'X';

    failures += expect_rejection(
        "invalid magic", data, FILE_SIZE) != 0;

    data[0] = 'T';

    /* Truncated payload. */
    failures += expect_rejection(
        "truncated payload", data, FILE_SIZE - 4) != 0;

    /* Unexpected trailing byte. */
    data[FILE_SIZE] = 0;

    failures += expect_rejection(
        "oversized file", data, FILE_SIZE + 1) != 0;

    /* Restore valid file and insert a quiet NaN. */
    make_valid_file(data);

    write_u32_le(
        data + TTM_HEADER_SIZE,
        UINT32_C(0x7fc00000)
    );

    failures += expect_rejection(
        "NaN weight", data, FILE_SIZE) != 0;

    free(data);

    if (failures != 0) {
        fprintf(stderr, "%d malformed-file tests failed\n", failures);
        return 1;
    }

    printf("MODEL LOADER INVALID INPUT PASS\n");
    return 0;
}
