#ifndef MODEL_FILE_H
#define MODEL_FILE_H

#include <stddef.h>
#include "model_loader.h"

int ttm_load_file(
    const char *path,
    TTModelStorage *storage
);

#endif