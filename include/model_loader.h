#ifndef MODEL_LOADER_H
#define MODEL_LOADER_H

#include <stddef.h>
#include "model.h"

typedef struct {
    TTModel model;

    /* Owns all decoded floating-point weights */
    float *weights;

    /* Owns per-layer pointer arrays */
    const float **WQ;
    const float **WK;
    const float **WV;
    const float **WO;

    const float **gamma1;
    const float **beta1;

    const float **W1;
    const float **b1;
    const float **W2;
    const float **b2;

    const float **gamma2;
    const float **beta2;

} TTModelStorage;

int ttm_load_memory(
    const unsigned char *data,
    size_t length,
    TTModelStorage *storage
);

void ttm_free(TTModelStorage *storage);

#endif