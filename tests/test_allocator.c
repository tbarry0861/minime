
#include <stdio.h>
#include <stdlib.h>

#include "tt_alloc.h"

static int alloc_count = 0;
static int dealloc_count = 0;

static void *test_alloc(size_t size, void *context)
{
    (void)context;
    alloc_count++;
    return malloc(size);
}

static void test_dealloc(void *ptr, void *context)
{
    (void)context;
    dealloc_count++;
    free(ptr);
}

int main(void)
{
    /* Test default allocator. */
    int *values = tt_alloc(10 * sizeof(int));

    if (!values) {
        fprintf(stderr, "default allocation failed\n");
        return 1;
    }

    for (int i = 0; i < 10; i++)
        values[i] = i * 10;

    if (values[5] != 50) {
        tt_dealloc(values);
        return 1;
    }

    tt_dealloc(values);

    /* Install custom allocator. */
    TTAllocator allocator = {
        test_alloc,
        test_dealloc,
        NULL
    };

    tt_set_allocator(&allocator);

    values = tt_alloc(10 * sizeof(int));

    if (!values || alloc_count != 1) {
        fprintf(stderr, "custom allocation failed\n");
        tt_set_allocator(NULL);
        return 1;
    }

    values[5] = 123;

    if (values[5] != 123) {
        tt_dealloc(values);
        tt_set_allocator(NULL);
        return 1;
    }

    tt_dealloc(values);

    if (dealloc_count != 1) {
        fprintf(stderr, "custom deallocation failed\n");
        tt_set_allocator(NULL);
        return 1;
    }

    /* Restore default allocator. */
    tt_set_allocator(NULL);

    printf("ALLOCATOR PASS\n");
    return 0;
}
