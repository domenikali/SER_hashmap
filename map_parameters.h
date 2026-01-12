#pragma once
#include <stdint.h>

#define SENTINEL_EMPTY 0xFFFFFFFF 
#define SENTINEL_DELETED 0xFFFFFFFE

struct MapParams {
    uint32_t* input_keys;
    uint32_t* output_values;
    uint32_t  num_queries;

    const uint32_t* map_slots;   // The Keys
    const uint32_t* map_values;  // The Values
    uint32_t        capacity;    // Map Size
    uint32_t        empty_sentinel;
};
