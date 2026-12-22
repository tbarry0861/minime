#include <stdio.h>
#include <string.h>

#include "model_format.h"

static void write_u32_le(unsigned char *p, uint32_t value)
{
    p[0] = (unsigned char)value;
    p[1] = (unsigned char)(value >> 8);
    p[2] = (unsigned char)(value >> 16);
    p[3] = (unsigned char)(value >> 24);
}

int main(void)
{
    unsigned char data[TTM_HEADER_SIZE] = {0};

    memcpy(data, TTM_MAGIC, 4);

    write_u32_le(data + 4, TTM_VERSION);
    write_u32_le(data + 8, TTM_HEADER_SIZE);

    write_u32_le(data + 12, 256); /* vocabulary */
    write_u32_le(data + 16, 64);  /* context */
    write_u32_le(data + 20, 64);  /* embedding */
    write_u32_le(data + 24, 4);   /* heads */
    write_u32_le(data + 28, 256); /* hidden */
    write_u32_le(data + 32, 2);   /* layers */

    TTMHeader header = {0};

    if (ttm_parse_header(data, sizeof(data), &header) != 0) {
        puts("HEADER PARSE FAILED");
        return 1;
    }

    if (header.vocab_size != 256 ||
        header.max_seq_len != 64 ||
        header.embed_dim != 64 ||
        header.num_heads != 4 ||
        header.hidden_dim != 256 ||
        header.num_layers != 2) {
        puts("HEADER VALUES FAILED");
        return 1;
    }

    /* Invalid magic must be rejected. */
    data[0] = 'X';

    if (ttm_parse_header(data, sizeof(data), &header) == 0) {
        puts("INVALID MAGIC ACCEPTED");
        return 1;
    }

    puts("MODEL FORMAT PASS");
    return 0;
}