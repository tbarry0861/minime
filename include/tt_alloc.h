#ifndef TT_ALLOC_H
#define TT_ALLOC_H

#include <stddef.h>

typedef struct {
    void *(*alloc)(size_t size, void *context);
    void (*dealloc)(void *ptr, void *context);
    void *context;
} TTAllocator;

void tt_set_allocator(const TTAllocator *allocator);
void *tt_alloc(size_t size);
void tt_dealloc(void *ptr);

#endif