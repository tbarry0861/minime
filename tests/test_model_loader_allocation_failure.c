
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#include "model_format.h"
#include "model_loader.h"
#include "tt_alloc.h"

#define FLOAT_COUNT 54
#define FILE_SIZE (TTM_HEADER_SIZE + FLOAT_COUNT * 4)
#define ALLOCATION_POINTS 13

typedef struct {
    size_t fail_at;
    size_t attempts;
    size_t successful;
    size_t deallocated;
    size_t live;
    int failure_triggered;
} AllocState;

static void *test_alloc(size_t size, void *context)
{
    AllocState *state = context;

    state->attempts++;

    if (state->attempts == state->fail_at) {
        state->failure_triggered = 1;
        return NULL;
    }

    void *ptr = malloc(size);

    if (ptr) {
        state->successful++;
        state->live++;
    }

    return ptr;
}

static void test_dealloc(void *ptr, void *context)
{
    AllocState *state = context;

    if (!ptr)
        return;

    free(ptr);
    state->deallocated++;
    state->live--;
}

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

int main(void)
{
    unsigned char *data = malloc(FILE_SIZE);

    if (!data) {
        puts("TEST SETUP ALLOCATION FAILED");
        return 1;
    }

    make_valid_file(data);

    /*
     * Test every model-loader allocation failure point.
     */
    for (size_t fail_at = 1;
         fail_at <= ALLOCATION_POINTS;
         fail_at++) {

        AllocState state = {0};
        state.fail_at = fail_at;

        TTAllocator allocator = {
            test_alloc,
            test_dealloc,
            &state
        };

        tt_set_allocator(&allocator);

        TTModelStorage storage = {0};

        int result = ttm_load_memory(data, FILE_SIZE, &storage);

        if (result == 0) {
            printf(
                "FAIL: loader succeeded at injected failure %zu\n",
                fail_at
            );
            ttm_free(&storage);
            free(data);
            tt_set_allocator(NULL);
            return 1;
        }

        if (!state.failure_triggered) {
            printf(
                "FAIL: allocation failure %zu was not triggered\n",
                fail_at
            );
            free(data);
            tt_set_allocator(NULL);
            return 1;
        }

        if (state.live != 0 ||
            state.successful != state.deallocated) {
            printf(
                "FAIL: memory leak at point %zu "
                "(successful=%zu freed=%zu live=%zu)\n",
                fail_at,
                state.successful,
                state.deallocated,
                state.live
            );
            free(data);
            tt_set_allocator(NULL);
            return 1;
        }

        if (!storage_is_empty(&storage)) {
            printf(
                "FAIL: storage not cleared at point %zu\n",
                fail_at
            );
            free(data);
            tt_set_allocator(NULL);
            return 1;
        }

        printf(
            "PASS: fail_at=%zu attempts=%zu allocations=%zu freed=%zu\n",
            fail_at,
            state.attempts,
            state.successful,
            state.deallocated
        );
    }

    /*
     * Test a normal load and free cycle.
     */
    AllocState state = {0};

    TTAllocator allocator = {
        test_alloc,
        test_dealloc,
        &state
    };

    tt_set_allocator(&allocator);

    TTModelStorage storage = {0};

    if (ttm_load_memory(data, FILE_SIZE, &storage) != 0) {
        puts("FAIL: normal model load failed");
        free(data);
        tt_set_allocator(NULL);
        return 1;
    }

    if (state.live == 0) {
        puts("FAIL: successful load allocated no storage");
        ttm_free(&storage);
        free(data);
        tt_set_allocator(NULL);
        return 1;
    }

    ttm_free(&storage);

    if (state.live != 0 ||
        state.successful != state.deallocated) {
        puts("FAIL: normal model cleanup leaked memory");
        free(data);
        tt_set_allocator(NULL);
        return 1;
    }

    /*
     * Restore the default allocator before repeated lifecycle testing.
     */
    tt_set_allocator(NULL);

    /*
     * Repeat model loading and freeing 1,000 times.
     */
    for (int i = 0; i < 1000; i++) {
        TTModelStorage repeated_storage = {0};

        if (ttm_load_memory(
                data,
                FILE_SIZE,
                &repeated_storage) != 0) {
            printf("FAIL: load iteration %d\n", i);
            free(data);
            return 1;
        }

        if (!repeated_storage.model.token_embeddings ||
            !repeated_storage.model.position_embeddings) {
            printf("FAIL: invalid model at iteration %d\n", i);
            ttm_free(&repeated_storage);
            free(data);
            return 1;
        }

        ttm_free(&repeated_storage);

        if (!storage_is_empty(&repeated_storage)) {
            printf(
                "FAIL: storage not cleared at iteration %d\n",
                i
            );
            free(data);
            return 1;
        }
    }

    free(data);

    puts("MODEL LOADER ALLOCATION FAILURE PASS");
    puts("MODEL LOADER 1000-CYCLE TEST PASS");

    return 0;
}