#include <optix.h>
#include <optix_device.h>
#include "map_parameters.h"

extern "C" { __constant__ MapParams params; }

// Murmur3 Hash 
__forceinline__ __device__ uint32_t hash_func(uint32_t k) {
    k ^= k >> 16;
    k *= 0x85ebca6b;
    k ^= k >> 13;
    k *= 0xc2b2ae35;
    k ^= k >> 16;
    return k;
}

extern "C" __global__ void __raygen__find_ser_v7() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    unsigned int tid = idx.x + idx.y * dim.x;
    if (tid >= params.num_queries) return;

    uint32_t search_key = params.input_keys[tid];
    uint32_t hash = hash_func(search_key);

    uint32_t slot = __umulhi(hash, params.capacity);

    const uint4* __restrict__ slots_vec = (const uint4*)params.map_slots;
    
    uint32_t vec_capacity = params.capacity >> 2; 
    uint32_t vec_slot = slot >> 2;              
    uint32_t offset_in_vec = slot & 3;          

    uint32_t result = SENTINEL_EMPTY;

    uint4 curr_packet = slots_vec[vec_slot];
    unsigned int hint; 

    if (offset_in_vec <= 0) {
        if (curr_packet.x == SENTINEL_EMPTY) goto done;
        if (curr_packet.x == search_key) { result = params.map_values[vec_slot * 4 + 0]; goto done; }
    }
    if (offset_in_vec <= 1) {
        if (curr_packet.y == SENTINEL_EMPTY) goto done;
        if (curr_packet.y == search_key) { result = params.map_values[vec_slot * 4 + 1]; goto done; }
    }
    if (offset_in_vec <= 2) {
        if (curr_packet.z == SENTINEL_EMPTY) goto done;
        if (curr_packet.z == search_key) { result = params.map_values[vec_slot * 4 + 2]; goto done; }
    }
    {
        if (curr_packet.w == SENTINEL_EMPTY) goto done;
        if (curr_packet.w == search_key) { result = params.map_values[vec_slot * 4 + 3]; goto done; }
    }

    vec_slot++;
    if (vec_slot >= vec_capacity) vec_slot = 0;

    hint = vec_slot >> 17; 
    optixReorder(hint,8);

    curr_packet = slots_vec[vec_slot];
    #pragma unroll 6
    for (int i = 0; i < 2000000000; ++i) {
	
        uint32_t next_vec_slot = vec_slot + 1;
        if (next_vec_slot >= vec_capacity) next_vec_slot = 0;
        uint4 next_packet = slots_vec[next_vec_slot];

        uint32_t match_mask = 0;
        if (curr_packet.x == search_key) match_mask |= 1;
        if (curr_packet.y == search_key) match_mask |= 2;
        if (curr_packet.z == search_key) match_mask |= 4;
        if (curr_packet.w == search_key) match_mask |= 8;
        
        if (match_mask) {
            int lane = __ffs(match_mask) - 1;
            result = params.map_values[vec_slot * 4 + lane];
            goto done;
        }

        uint32_t empty_mask = 0;
        if (curr_packet.x == SENTINEL_EMPTY) empty_mask |= 1;
        if (curr_packet.y == SENTINEL_EMPTY) empty_mask |= 2;
        if (curr_packet.z == SENTINEL_EMPTY) empty_mask |= 4;
        if (curr_packet.w == SENTINEL_EMPTY) empty_mask |= 8;

        if (empty_mask) goto done;

        curr_packet = next_packet;
        vec_slot = next_vec_slot;
    }

done:
    params.output_values[tid] = result;
}
extern "C" __global__ void __raygen__find_ser_v6() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    unsigned int tid = idx.x + idx.y * dim.x;
    if (tid >= params.num_queries) return;

    uint32_t search_key = params.input_keys[tid];
    uint32_t hash = hash_func(search_key);

    uint32_t slot = __umulhi(hash, params.capacity);

    const uint4* __restrict__ slots_vec = (const uint4*)params.map_slots;
    
    uint32_t vec_capacity = params.capacity >> 2; 
    uint32_t vec_slot = slot >> 2;              
    uint32_t offset_in_vec = slot & 3;          

    uint32_t result = SENTINEL_EMPTY;

    uint4 curr_packet = slots_vec[vec_slot];
    unsigned int hint; 

    if (offset_in_vec <= 0) {
        if (curr_packet.x == SENTINEL_EMPTY) goto done;
        if (curr_packet.x == search_key) { result = params.map_values[vec_slot * 4 + 0]; goto done; }
    }
    if (offset_in_vec <= 1) {
        if (curr_packet.y == SENTINEL_EMPTY) goto done;
        if (curr_packet.y == search_key) { result = params.map_values[vec_slot * 4 + 1]; goto done; }
    }
    if (offset_in_vec <= 2) {
        if (curr_packet.z == SENTINEL_EMPTY) goto done;
        if (curr_packet.z == search_key) { result = params.map_values[vec_slot * 4 + 2]; goto done; }
    }
    {
        if (curr_packet.w == SENTINEL_EMPTY) goto done;
        if (curr_packet.w == search_key) { result = params.map_values[vec_slot * 4 + 3]; goto done; }
    }

    vec_slot++;
    if (vec_slot >= vec_capacity) vec_slot = 0;

    hint = vec_slot >> 17; 
    optixReorder(hint,8);

    curr_packet = slots_vec[vec_slot];

    #pragma unroll 16
    for (int i = 0; i < 2000000000; ++i) {

        uint32_t next_vec_slot = vec_slot + 1;
        if (next_vec_slot >= vec_capacity) next_vec_slot = 0;
        uint4 next_packet = slots_vec[next_vec_slot];

        uint32_t match_mask = 0;
        if (curr_packet.x == search_key) match_mask |= 1;
        if (curr_packet.y == search_key) match_mask |= 2;
        if (curr_packet.z == search_key) match_mask |= 4;
        if (curr_packet.w == search_key) match_mask |= 8;
        
        if (match_mask) {
            int lane = __ffs(match_mask) - 1;
            result = params.map_values[vec_slot * 4 + lane];
            goto done;
        }

        uint32_t empty_mask = 0;
        if (curr_packet.x == SENTINEL_EMPTY) empty_mask |= 1;
        if (curr_packet.y == SENTINEL_EMPTY) empty_mask |= 2;
        if (curr_packet.z == SENTINEL_EMPTY) empty_mask |= 4;
        if (curr_packet.w == SENTINEL_EMPTY) empty_mask |= 8;

        if (empty_mask) goto done;

        curr_packet = next_packet;
        vec_slot = next_vec_slot;
    }

done:
    params.output_values[tid] = result;
}
__forceinline__ __device__ uint32_t probe_key(uint32_t key, uint32_t capacity, const uint4* slots_vec, const uint32_t* values) {
    uint32_t hash = hash_func(key);
    uint32_t slot = hash % capacity;
    uint32_t vec_capacity = capacity / 4;
    uint32_t vec_slot = slot / 4;

    for (int i = 0; i < 32; ++i) { 
        uint4 packet = slots_vec[vec_slot];

        if (packet.x == key) return values[vec_slot * 4 + 0];
        if (packet.y == key) return values[vec_slot * 4 + 1];
        if (packet.z == key) return values[vec_slot * 4 + 2];
        if (packet.w == key) return values[vec_slot * 4 + 3];
        
        if (packet.x == SENTINEL_EMPTY || packet.y == SENTINEL_EMPTY || 
            packet.z == SENTINEL_EMPTY || packet.w == SENTINEL_EMPTY) return SENTINEL_EMPTY;

        vec_slot = (vec_slot + 1);
        if (vec_slot >= vec_capacity) vec_slot = 0;
    }
    return SENTINEL_EMPTY;
}
/*
__device__ __forceinline__ uint4 load_streaming_uint4(const void* ptr) {
    uint4 ret;
    asm volatile (
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
        : "l"(ptr)                                           
    );
    return ret;
}
*/


__forceinline__ __device__ uint32_t fast_mod(uint32_t hash, uint32_t n) {
    uint64_t full = (uint64_t)hash * (uint64_t)n;
    return (uint32_t)(full >> 32);
}

extern "C" __global__ void __raygen__find_ser_v5() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    unsigned int tid = idx.x + idx.y * dim.x;
    if (tid >= params.num_queries) return;

    uint32_t search_key = params.input_keys[tid];
    uint32_t hash = hash_func(search_key);

    uint32_t slot = __umulhi(hash, params.capacity);

    const uint4* __restrict__ slots_vec = (const uint4*)params.map_slots;
    
    uint32_t vec_capacity = params.capacity >> 2; 
    uint32_t vec_slot = slot >> 2;              
    uint32_t offset_in_vec = slot & 3;          

    uint32_t result = SENTINEL_EMPTY;

    uint4 curr_packet = slots_vec[vec_slot];
    unsigned int hint; 
    if (offset_in_vec <= 0) {
        if (curr_packet.x == SENTINEL_EMPTY) goto done;
        if (curr_packet.x == search_key) { result = params.map_values[vec_slot * 4 + 0]; goto done; }
    }
    if (offset_in_vec <= 1) {
        if (curr_packet.y == SENTINEL_EMPTY) goto done;
        if (curr_packet.y == search_key) { result = params.map_values[vec_slot * 4 + 1]; goto done; }
    }
    if (offset_in_vec <= 2) {
        if (curr_packet.z == SENTINEL_EMPTY) goto done;
        if (curr_packet.z == search_key) { result = params.map_values[vec_slot * 4 + 2]; goto done; }
    }
    {
        if (curr_packet.w == SENTINEL_EMPTY) goto done;
        if (curr_packet.w == search_key) { result = params.map_values[vec_slot * 4 + 3]; goto done; }
    }

    vec_slot++;
    if (vec_slot >= vec_capacity) vec_slot = 0;

    hint = vec_slot >> 3; 
    optixReorder(hint, 1);

    curr_packet = slots_vec[vec_slot];

    #pragma unroll 16
    for (int i = 0; i < 1024; ++i) {

        uint32_t next_vec_slot = vec_slot + 1;
        if (next_vec_slot >= vec_capacity) next_vec_slot = 0;
        uint4 next_packet = slots_vec[next_vec_slot];

        uint32_t match_mask = 0;
        if (curr_packet.x == search_key) match_mask |= 1;
        if (curr_packet.y == search_key) match_mask |= 2;
        if (curr_packet.z == search_key) match_mask |= 4;
        if (curr_packet.w == search_key) match_mask |= 8;
        
        if (match_mask) {
            int lane = __ffs(match_mask) - 1;
            result = params.map_values[vec_slot * 4 + lane];
            goto done;
        }

        uint32_t empty_mask = 0;
        if (curr_packet.x == SENTINEL_EMPTY) empty_mask |= 1;
        if (curr_packet.y == SENTINEL_EMPTY) empty_mask |= 2;
        if (curr_packet.z == SENTINEL_EMPTY) empty_mask |= 4;
        if (curr_packet.w == SENTINEL_EMPTY) empty_mask |= 8;

        if (empty_mask) goto done;

        curr_packet = next_packet;
        vec_slot = next_vec_slot;
    }

done:
    params.output_values[tid] = result;
}
extern "C" __global__ void __raygen__find_ser_v4() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    unsigned int tid = idx.x + idx.y * dim.x;

    if (tid >= params.num_queries) return;

    uint32_t search_key = params.input_keys[tid];
    uint32_t hash = hash_func(search_key); 

    uint32_t slot = hash % params.capacity;

    const uint4* slots_vec = (const uint4*)params.map_slots;
    uint32_t vec_capacity = params.capacity >> 2; 
    uint32_t vec_slot = slot >> 2;            
    uint32_t offset_in_vec = slot & 3;          

    uint32_t result = SENTINEL_EMPTY;


    uint4 packet = slots_vec[vec_slot];
    unsigned int hint;

    if (offset_in_vec <= 0) {
        if (packet.x == SENTINEL_EMPTY) goto done;
        if (packet.x == search_key) { result = params.map_values[vec_slot * 4 + 0]; goto done; }
    }
    if (offset_in_vec <= 1) {
        if (packet.y == SENTINEL_EMPTY) goto done;
        if (packet.y == search_key) { result = params.map_values[vec_slot * 4 + 1]; goto done; }
    }
    if (offset_in_vec <= 2) {
        if (packet.z == SENTINEL_EMPTY) goto done;
        if (packet.z == search_key) { result = params.map_values[vec_slot * 4 + 2]; goto done; }
    }
    {
        if (packet.w == SENTINEL_EMPTY) goto done;
        if (packet.w == search_key) { result = params.map_values[vec_slot * 4 + 3]; goto done; }
    }


    vec_slot++;
    if (vec_slot >= vec_capacity) vec_slot = 0;

    hint = vec_slot >> 3;
    optixReorder(hint, 1);

    for (int i = 0; i < 1024; ++i) {

        packet = slots_vec[vec_slot];

        bool match = (packet.x == search_key) | (packet.y == search_key) |
                     (packet.z == search_key) | (packet.w == search_key);
        bool empty = (packet.x == SENTINEL_EMPTY) | (packet.y == SENTINEL_EMPTY) |
                     (packet.z == SENTINEL_EMPTY) | (packet.w == SENTINEL_EMPTY);

        if (match || empty) {
            if (packet.x == search_key) { result = params.map_values[vec_slot * 4 + 0]; goto done; }
            if (packet.x == SENTINEL_EMPTY) goto done;

            if (packet.y == search_key) { result = params.map_values[vec_slot * 4 + 1]; goto done; }
            if (packet.y == SENTINEL_EMPTY) goto done;

            if (packet.z == search_key) { result = params.map_values[vec_slot * 4 + 2]; goto done; }
            if (packet.z == SENTINEL_EMPTY) goto done;

            if (packet.w == search_key) { result = params.map_values[vec_slot * 4 + 3]; goto done; }
            if (packet.w == SENTINEL_EMPTY) goto done;
        }

        vec_slot++;
        if (vec_slot >= vec_capacity) vec_slot = 0;
    }

done:
    params.output_values[tid] = result;
}

extern "C" __global__ void __raygen__find_ser_v3() {

    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    unsigned int tid = idx.x + idx.y * dim.x;

    if (tid >= params.num_queries) return;

    uint32_t search_key = params.input_keys[tid];
    uint32_t hash = hash_func(search_key);
    uint32_t slot = hash%params.capacity;

    unsigned int hint = slot >> 10;
    optixReorder(hint, 1);

    const uint4* slots_vec = (const uint4*)params.map_slots;
    uint32_t vec_capacity = params.capacity >> 2; 
    uint32_t vec_slot = slot >> 2;             
    uint32_t offset_in_vec = slot & 3;      

    uint32_t result = SENTINEL_EMPTY;
    for (int i = 0; i < 1024; ++i) {

        uint4 packet = slots_vec[vec_slot];

        if (i == 0) {
            if (offset_in_vec <= 0) {
                if (packet.x == SENTINEL_EMPTY) goto stop; 
                if (packet.x == search_key) { result = params.map_values[vec_slot * 4 + 0]; goto stop; }
            }
            if (offset_in_vec <= 1) {
                if (packet.y == SENTINEL_EMPTY) goto stop;
                if (packet.y == search_key) { result = params.map_values[vec_slot * 4 + 1]; goto stop; }
            }
            if (offset_in_vec <= 2) {
                if (packet.z == SENTINEL_EMPTY) goto stop;
                if (packet.z == search_key) { result = params.map_values[vec_slot * 4 + 2]; goto stop; }
            }
            {
                if (packet.w == SENTINEL_EMPTY) goto stop;
                if (packet.w == search_key) { result = params.map_values[vec_slot * 4 + 3]; goto stop; }
            }
        }
        else {
            bool match = (packet.x == search_key) | (packet.y == search_key) | 
                         (packet.z == search_key) | (packet.w == search_key);
            bool empty = (packet.x == SENTINEL_EMPTY) | (packet.y == SENTINEL_EMPTY) | 
                         (packet.z == SENTINEL_EMPTY) | (packet.w == SENTINEL_EMPTY);

            if (!match && !empty) {
                vec_slot++;
                if (vec_slot >= vec_capacity) vec_slot = 0;
                continue; 
            }

            if (packet.x == search_key) { result = params.map_values[vec_slot * 4 + 0]; goto stop; }
            if (packet.x == SENTINEL_EMPTY) goto stop;

            if (packet.y == search_key) { result = params.map_values[vec_slot * 4 + 1]; goto stop; }
            if (packet.y == SENTINEL_EMPTY) goto stop;

            if (packet.z == search_key) { result = params.map_values[vec_slot * 4 + 2]; goto stop; }
            if (packet.z == SENTINEL_EMPTY) goto stop;

            if (packet.w == search_key) { result = params.map_values[vec_slot * 4 + 3]; goto stop; }
            if (packet.w == SENTINEL_EMPTY) goto stop;
        }

        vec_slot++;
        if (vec_slot >= vec_capacity) vec_slot = 0;
    }

stop:
    params.output_values[tid] = result;
}

extern "C" __global__ void __raygen__find_ser_v2() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    unsigned int tid = idx.x + idx.y * dim.x;

    if (tid >= params.num_queries) return;

    uint32_t search_key = params.input_keys[tid];
    uint32_t hash = hash_func(search_key);
    uint32_t slot = hash % params.capacity;
    unsigned int hint = slot >> 10;
    optixReorder(hint, 1);

    const uint4* slots_vec = (const uint4*)params.map_slots;
    uint32_t vec_capacity = params.capacity >> 2; 
    uint32_t vec_slot = slot >> 2;            
    
    uint32_t offset_in_vec = slot & 3;         

    uint32_t result = SENTINEL_EMPTY;

    for (int i = 0; i < 1024; ++i) { 

        uint4 packet = slots_vec[vec_slot];

        if (i != 0 || offset_in_vec <= 0) {
            if (packet.x == SENTINEL_EMPTY) break; 
            if (packet.x == search_key) { 
                result = params.map_values[vec_slot * 4 + 0]; 
                goto done; 
            }
        }

        if (i != 0 || offset_in_vec <= 1) {
            if (packet.y == SENTINEL_EMPTY) break;
            if (packet.y == search_key) { 
                result = params.map_values[vec_slot * 4 + 1]; 
                goto done; 
            }
        }

        if (i != 0 || offset_in_vec <= 2) {
            if (packet.z == SENTINEL_EMPTY) break;
            if (packet.z == search_key) { 
                result = params.map_values[vec_slot * 4 + 2]; 
                goto done; 
            }
        }

        {
            if (packet.w == SENTINEL_EMPTY) break;
            if (packet.w == search_key) { 
                result = params.map_values[vec_slot * 4 + 3]; 
                goto done; 
            }
        }

        vec_slot++;
        if (vec_slot >= vec_capacity) vec_slot = 0; 
    }

done:
    params.output_values[tid] = result;
}
extern "C" __global__ void __raygen__find_ser() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    unsigned int tid = idx.x + idx.y * dim.x;

    if (tid >= params.num_queries) return;

    uint32_t search_key = params.input_keys[tid];
    uint32_t hash = hash_func(search_key);
    uint32_t slot =  __umulhi(hash, params.capacity);

    unsigned int hint = slot >> 10; 
    optixReorder(hint, 8);
    const uint32_t*  __restrict__ slot_vec = (uint32_t*)params.map_slots;
    uint32_t result = SENTINEL_EMPTY;
    #pragma unroll 8
    for (uint32_t i = 0; i < 2000000000; ++i) { 
        uint32_t stored = slot_vec[slot];
        if (stored == SENTINEL_EMPTY) break;
        if (stored == search_key) {
            result = params.map_values[slot];
            break;
        }
        slot = (slot + 1) % params.capacity;
    }
    params.output_values[tid] = result;
}

extern "C" __global__ void __miss__ms() {}
