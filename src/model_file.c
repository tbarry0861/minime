// Model file loading

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "model_file.h"

int ttm_load_file(
    const char *path,
    TTModelStorage *storage
)
{
    if (!path || !storage)
        return -1;

    FILE *file = fopen(path, "rb");

    if (!file)
        return -1;

    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return -1;
    }

    long file_size = ftell(file);

    if (file_size < 0 ||
        (uintmax_t)file_size > SIZE_MAX) {
        fclose(file);
        return -1;
    }

    if (fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return -1;
    }

    size_t size = (size_t)file_size;

    unsigned char *buffer = malloc(size ? size : 1);

    if (!buffer) {
        fclose(file);
        return -1;
    }

    if (fread(buffer, 1, size, file) != size) {
        free(buffer);
        fclose(file);
        return -1;
    }

    if (fclose(file) != 0) {
        free(buffer);
        return -1;
    }

    int result = ttm_load_memory(buffer, size, storage);

    free(buffer);

    return result;
}