// Allocation management and failure testing
#include <stdlib.h>
#include "tt_alloc.h"

static void *default_alloc(size_t size, void *context)
{
    (void)context;
    return malloc(size);
}

static void default_dealloc(void *ptr, void *context)
{
    (void)context;
    free(ptr);
}

static TTAllocator current_allocator = {
    default_alloc,
    default_dealloc,
    NULL
};

void tt_set_allocator(const TTAllocator *allocator)
{
    if (!allocator || !allocator->alloc || !allocator->dealloc) {
        current_allocator.alloc = default_alloc;
        current_allocator.dealloc = default_dealloc;
        current_allocator.context = NULL;
        return;
    }

    current_allocator = *allocator;
}

void *tt_alloc(size_t size)
{
    if (size == 0)
        return NULL;

    return current_allocator.alloc(size, current_allocator.context);
}

void tt_dealloc(void *ptr)
{
    if (ptr)
        current_allocator.dealloc(ptr, current_allocator.context);
}