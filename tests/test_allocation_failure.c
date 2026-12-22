
#include <stdio.h>
#include <stdlib.h>

#include "tt_alloc.h"
#include "model_file.h"
#include "inference.h"
#include "tokenizer.h"

#define MAX_FAILURE_POINTS 512
#define MAX_PROMPT_SIZE 64
#define PROMPT "Hello"

typedef struct {
    int attempts;
    int allocations;
    int deallocations;
    int live;
    int fail_at;
    int failure_triggered;
} FailureAllocator;

static void *failure_alloc(size_t size, void *context)
{
    FailureAllocator *state = context;

    state->attempts++;

    if (state->attempts == state->fail_at) {
        state->failure_triggered = 1;
        return NULL;
    }

    void *ptr = malloc(size);

    if (ptr) {
        state->allocations++;
        state->live++;
    }

    return ptr;
}

static void failure_dealloc(void *ptr, void *context)
{
    FailureAllocator *state = context;

    if (!ptr)
        return;

    state->deallocations++;
    state->live--;

    free(ptr);
}

int main(void)
{
    TTModelStorage storage = {0};
    int result = 1;
    int token_ids[MAX_PROMPT_SIZE];

    if (ttm_load_file("model/weights.ttm", &storage) != 0) {
        fprintf(stderr, "FAIL: model loading\n");
        goto cleanup;
    }

    int token_count = tokenizer_encode(
        PROMPT,
        token_ids,
        MAX_PROMPT_SIZE
    );

    if (token_count <= 0 ||
        token_count > storage.model.max_seq_len) {
        fprintf(stderr, "FAIL: tokenization\n");
        goto cleanup;
    }

    FailureAllocator state = {0};

    TTAllocator allocator = {
        failure_alloc,
        failure_dealloc,
        &state
    };

    int successful_run = 0;

    for (int fail_at = 1;
         fail_at <= MAX_FAILURE_POINTS;
         fail_at++) {

        state.attempts = 0;
        state.allocations = 0;
        state.deallocations = 0;
        state.live = 0;
        state.fail_at = fail_at;
        state.failure_triggered = 0;

        tt_set_allocator(&allocator);

        int next_token = -1;

        int status = inference_next_token(
            &storage.model,
            token_ids,
            token_count,
            &next_token
        );

        printf("DEBUG: fail_at=%d attempts=%d triggered=%d status=%d\n",
            fail_at,
            state.attempts,
            state.failure_triggered,
            status);

        tt_set_allocator(NULL);

        /* Verify allocation cleanup. */
        if (state.live != 0 ||
            state.allocations != state.deallocations) {

            fprintf(stderr,
                    "FAIL: allocation imbalance at failure point %d\n",
                    fail_at);

            fprintf(stderr,
                    "attempts=%d allocations=%d "
                    "deallocations=%d live=%d\n",
                    state.attempts,
                    state.allocations,
                    state.deallocations,
                    state.live);

            goto cleanup;
        }

        /* Verify injected failure was handled. */
        if (status != 0 && !state.failure_triggered) {
            fprintf(stderr,
                    "FAIL: inference failed without injected "
                    "allocation failure at point %d\n",
                    fail_at);
            goto cleanup;
        }

        if (status == 0 && state.failure_triggered) {
            fprintf(stderr,
                    "FAIL: inference succeeded despite injected "
                    "allocation failure at point %d\n",
                    fail_at);
            goto cleanup;
        }

        /* No failure injected: inference should succeed. */
        if (status == 0) {
            if (next_token < 0 ||
                next_token >= storage.model.vocab_size) {

                fprintf(stderr,
                        "FAIL: invalid token after recovery\n");
                goto cleanup;
            }

            successful_run = 1;

            printf("Inference succeeded when failure point was %d\n",
                   fail_at);

            break;
        }
    }

    if (!successful_run) {
        fprintf(stderr,
                "FAIL: allocation sweep exceeded %d attempts\n",
                MAX_FAILURE_POINTS);
        goto cleanup;
    }

    printf("ALLOCATION FAILURE TEST PASS\n");
    result = 0;

cleanup:
    tt_set_allocator(NULL);
    ttm_free(&storage);

    return result;
}
