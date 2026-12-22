#ifndef MODEL_FORMAT_H
#define MODEL_FORMAT_H

#include <stddef.h>
#include <stdint.h>

#define TTM_MAGIC "TTM1"
#define TTM_VERSION 1
#define TTM_HEADER_SIZE 36

typedef struct {
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t embed_dim;
    uint32_t num_heads;
    uint32_t hidden_dim;
    uint32_t num_layers;
} TTMHeader;

int ttm_parse_header(
    const unsigned char *data,
    size_t length,
    TTMHeader *header
);

#endif