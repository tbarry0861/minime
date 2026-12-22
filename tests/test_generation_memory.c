
#include <stdio.h>
#include <stdlib.h>

#include "tt_alloc.h"
#include "model_file.h"
#include "generation.h"
#include "tokenizer.h"

#define MAX_NEW_TOKENS 8
#define REPEAT_COUNT 100
#define PROMPT "Hello"

static int alloc_count = 0;
static int dealloc_count = 0;
static int live_allocations = 0;

static void *test_alloc(size_t size, void *context)
{
    (void)context;

    void *ptr = malloc(size);

    if (ptr) {
        alloc_count++;
        live_allocations++;
    }

    return ptr;
}

static void test_dealloc(void *ptr, void *context)
{
    (void)context;

    if (ptr) {
        dealloc_count++;
        live_allocations--;
        free(ptr);
    }
}

int main(void)
{
    TTModelStorage storage = {0};
    int result = 1;
    int *tokens = NULL;

    if (ttm_load_file("model/weights.ttm", &storage) != 0) {
        fprintf(stderr, "FAIL: model loading\n");
        goto cleanup;
    }

    int context_size = storage.model.max_seq_len;
    int capacity = context_size + MAX_NEW_TOKENS;

    tokens = malloc((size_t)capacity * sizeof(int));

    if (!tokens) {
        fprintf(stderr, "FAIL: token allocation\n");
        goto cleanup;
    }

    TTAllocator allocator = {
        test_alloc,
        test_dealloc,
        NULL
    };

    tt_set_allocator(&allocator);

    for (int run = 0; run < REPEAT_COUNT; run++) {
        int count = tokenizer_encode(
            PROMPT, tokens, (size_t)context_size
        );

        if (count <= 0) {
            fprintf(stderr, "FAIL: tokenization at run %d\n", run);
            goto reset_allocator;
        }

        if (generate_tokens(
                &storage.model, tokens, &count,
                capacity, MAX_NEW_TOKENS) != 0) {
            fprintf(stderr, "FAIL: generation at run %d\n", run);
            goto reset_allocator;
        }

        if (count != (int)(sizeof(PROMPT) - 1) +
                     MAX_NEW_TOKENS) {
            fprintf(stderr, "FAIL: token count at run %d\n", run);
            goto reset_allocator;
        }

        if (live_allocations != 0) {
            fprintf(stderr,
                    "FAIL: allocation leak after run %d (%d live)\n",
                    run, live_allocations);
            goto reset_allocator;
        }
    }

    printf("Generation runs: %d\n", REPEAT_COUNT);
    printf("Allocations: %d\n", alloc_count);
    printf("Deallocations: %d\n", dealloc_count);
    printf("Outstanding allocations: %d\n", live_allocations);

    if (alloc_count != dealloc_count || live_allocations != 0) {
        fprintf(stderr, "FAIL: allocator imbalance\n");
        goto reset_allocator;
    }

    printf("GENERATION MEMORY PASS\n");
    result = 0;

reset_allocator:
    tt_set_allocator(NULL);

cleanup:
    free(tokens);
    ttm_free(&storage);
    return result;
}
