#include <string.h>
#include "model_format.h"

static uint32_t read_u32_le(const unsigned char *p)
{
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

int ttm_parse_header(
    const unsigned char *data,
    size_t length,
    TTMHeader *header
)
{
    if (!data || !header || length < TTM_HEADER_SIZE)
        return -1;

    if (memcmp(data, TTM_MAGIC, 4) != 0)
        return -1;

    uint32_t version = read_u32_le(data + 4);
    uint32_t header_size = read_u32_le(data + 8);

    if (version != TTM_VERSION ||
        header_size != TTM_HEADER_SIZE)
        return -1;

    TTMHeader parsed = {
        .vocab_size = read_u32_le(data + 12),
        .max_seq_len = read_u32_le(data + 16),
        .embed_dim = read_u32_le(data + 20),
        .num_heads = read_u32_le(data + 24),
        .hidden_dim = read_u32_le(data + 28),
        .num_layers = read_u32_le(data + 32)
    };

    if (parsed.vocab_size == 0 ||
        parsed.max_seq_len == 0 ||
        parsed.embed_dim == 0 ||
        parsed.num_heads == 0 ||
        parsed.hidden_dim == 0 ||
        parsed.num_layers == 0 ||
        parsed.embed_dim % parsed.num_heads != 0)
        return -1;

    *header = parsed;
    return 0;
}