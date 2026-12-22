
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "model_file.h"
#include "model_format.h"

#define FLOAT_COUNT 54
#define FILE_SIZE (TTM_HEADER_SIZE + FLOAT_COUNT * 4)

#define TEST_FILE "tests/.tmp_model_file_test.ttm"

static void write_u32_le(unsigned char *p, uint32_t value)
{
    p[0] = (unsigned char)value;
    p[1] = (unsigned char)(value >> 8);
    p[2] = (unsigned char)(value >> 16);
    p[3] = (unsigned char)(value >> 24);
}

static void make_valid_file(unsigned char *data)
{
    memset(data, 0, FILE_SIZE);

    memcpy(data, TTM_MAGIC, 4);

    write_u32_le(data + 4, TTM_VERSION);
    write_u32_le(data + 8, TTM_HEADER_SIZE);

    write_u32_le(data + 12, 2); /* vocab */
    write_u32_le(data + 16, 2); /* context */
    write_u32_le(data + 20, 2); /* embedding */
    write_u32_le(data + 24, 1); /* heads */
    write_u32_le(data + 28, 2); /* hidden */
    write_u32_le(data + 32, 1); /* layers */
}

static int write_test_file(
    const char *path,
    const unsigned char *data,
    size_t size)
{
    FILE *file = fopen(path, "wb");

    if (!file)
        return -1;

    int result = 0;

    if (fwrite(data, 1, size, file) != size)
        result = -1;

    if (fclose(file) != 0)
        result = -1;

    return result;
}

static int storage_is_empty(const TTModelStorage *storage)
{
    return storage->weights == NULL &&
           storage->WQ == NULL &&
           storage->WK == NULL &&
           storage->WV == NULL &&
           storage->WO == NULL &&
           storage->gamma1 == NULL &&
           storage->beta1 == NULL &&
           storage->W1 == NULL &&
           storage->b1 == NULL &&
           storage->W2 == NULL &&
           storage->b2 == NULL &&
           storage->gamma2 == NULL &&
           storage->beta2 == NULL &&
           storage->model.vocab_size == 0;
}

static int expect_failure(const char *name, const char *path)
{
    TTModelStorage storage = {0};

    if (ttm_load_file(path, &storage) == 0) {
        printf("FAIL: %s was accepted\n", name);
        ttm_free(&storage);
        return -1;
    }

    if (!storage_is_empty(&storage)) {
        printf("FAIL: storage not empty after %s\n", name);
        ttm_free(&storage);
        return -1;
    }

    printf("PASS: %s\n", name);
    return 0;
}

int main(void)
{
    unsigned char *data = malloc(FILE_SIZE);

    if (!data) {
        puts("TEST SETUP ALLOCATION FAILED");
        return 1;
    }

    make_valid_file(data);

    int failures = 0;

    /* Invalid arguments. */
    TTModelStorage storage = {0};

    if (ttm_load_file(NULL, &storage) == 0) {
        puts("FAIL: NULL path accepted");
        failures++;
    } else {
        puts("PASS: NULL path rejected");
    }

    if (ttm_load_file(TEST_FILE, NULL) == 0) {
        puts("FAIL: NULL storage accepted");
        failures++;
    } else {
        puts("PASS: NULL storage rejected");
    }

    /* Missing file. */
    remove(TEST_FILE);

    failures += expect_failure(
        "missing file",
        TEST_FILE
    ) != 0;

    /* Empty file. */
    if (write_test_file(TEST_FILE, data, 0) != 0) {
        puts("FAIL: could not create empty test file");
        failures++;
    } else {
        failures += expect_failure(
            "empty file",
            TEST_FILE
        ) != 0;
    }

    /* Truncated header. */
    if (write_test_file(TEST_FILE, data, 12) != 0) {
        puts("FAIL: could not create truncated header file");
        failures++;
    } else {
        failures += expect_failure(
            "truncated header",
            TEST_FILE
        ) != 0;
    }

    /* Truncated payload. */
    if (write_test_file(
            TEST_FILE,
            data,
            FILE_SIZE - 4) != 0) {
        puts("FAIL: could not create truncated payload file");
        failures++;
    } else {
        failures += expect_failure(
            "truncated payload",
            TEST_FILE
        ) != 0;
    }

    /* Invalid magic. */
    data[0] = 'X';

    if (write_test_file(TEST_FILE, data, FILE_SIZE) != 0) {
        puts("FAIL: could not create invalid magic file");
        failures++;
    } else {
        failures += expect_failure(
            "invalid magic",
            TEST_FILE
        ) != 0;
    }

    /* Restore valid data and verify successful loading. */
    make_valid_file(data);

    if (write_test_file(TEST_FILE, data, FILE_SIZE) != 0) {
        puts("FAIL: could not create valid model file");
        failures++;
    } else {
        TTModelStorage valid_storage = {0};

        if (ttm_load_file(TEST_FILE, &valid_storage) != 0) {
            puts("FAIL: valid model file rejected");
            failures++;
        } else {
            if (valid_storage.model.vocab_size != 2 ||
                valid_storage.model.embed_dim != 2) {
                puts("FAIL: valid model dimensions incorrect");
                failures++;
            } else {
                puts("PASS: valid model file loaded");
            }

            ttm_free(&valid_storage);
        }
    }

    remove(TEST_FILE);
    free(data);

    if (failures != 0) {
        printf("MODEL FILE FAILURE TEST: %d failures\n", failures);
        return 1;
    }

    puts("MODEL FILE FAILURE TEST PASS");
    return 0;
}
