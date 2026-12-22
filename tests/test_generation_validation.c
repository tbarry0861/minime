
#include <stdio.h>

#include "model.h"
#include "generation.h"

#define CHECK(condition, message) \
    do { \
        if (!(condition)) { \
            printf("FAIL: %s\n", message); \
            return 1; \
        } \
        printf("PASS: %s\n", message); \
    } while (0)

int main(void)
{
    TTModel model = {
        .vocab_size = 256,
        .max_seq_len = 4
    };

    int tokens[4] = {10, 20, 0, 0};
    int count = 2;

    int invalid_negative[] = {-1};
    int invalid_large[] = {256};
    int invalid_count;

    invalid_count = 1;
    CHECK(
        generate_tokens(&model, invalid_negative,
                        &invalid_count, 1, 1) == -1,
        "negative prompt token rejected"
    );

    invalid_count = 1;
    CHECK(
        generate_tokens(&model, invalid_large,
                        &invalid_count, 1, 1) == -1,
        "out-of-vocabulary prompt token rejected"
    );

    CHECK(
        generate_tokens(&model, tokens, &count, 4, 0) == 0,
        "zero-token generation succeeds"
    );

    CHECK(count == 2, "zero-token generation preserves count");
    CHECK(tokens[0] == 10 && tokens[1] == 20,
          "zero-token generation preserves prompt");

    CHECK(
        generate_tokens(NULL, tokens, &count, 4, 0) == -1,
        "NULL model rejected"
    );

    CHECK(
        generate_tokens(&model, NULL, &count, 4, 0) == -1,
        "NULL token buffer rejected"
    );

    CHECK(
        generate_tokens(&model, tokens, NULL, 4, 0) == -1,
        "NULL token count rejected"
    );

    CHECK(
        generate_tokens(&model, tokens, &count, 0, 0) == -1,
        "zero capacity rejected"
    );

    CHECK(
        generate_tokens(&model, tokens, &count, 4, -1) == -1,
        "negative generation limit rejected"
    );

    CHECK(
        generate_tokens(&model, tokens, &count, 4, 3) == -1,
        "insufficient output capacity rejected"
    );

    count = 0;
    CHECK(
        generate_tokens(&model, tokens, &count, 4, 0) == -1,
        "empty prompt rejected"
    );

    count = 5;
    CHECK(
        generate_tokens(&model, tokens, &count, 4, 0) == -1,
        "prompt exceeding capacity rejected"
    );

    count = 2;
    model.max_seq_len = 1;
    CHECK(
        generate_tokens(&model, tokens, &count, 4, 0) == -1,
        "prompt exceeding model context rejected"
    );

    puts("GENERATION VALIDATION TEST PASS");
    return 0;
}
