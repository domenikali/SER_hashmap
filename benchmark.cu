#include <iostream>
#include <vector>
#include <random>
#include <algorithm>
#include <iomanip>
#include <fstream>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>
#include <optix_function_table_definition.h>
#include "map_parameters.h"
#define MAX_PROBES 2000000000

#define CUDA_CHECK(call) { cudaError_t err = call; if(err != cudaSuccess) { fprintf(stderr, "CUDA Error: %s at line %d\n", cudaGetErrorString(err), __LINE__); exit(1); } }
#define OPTIX_CHECK(call) { OptixResult res = call; if(res != OPTIX_SUCCESS) { fprintf(stderr, "OptiX Error: %s at line %d\n", optixGetErrorName(res), __LINE__); exit(1); } }

static void context_log_cb(unsigned int level, const char* tag, const char* message, void* /*cbdata */) {
    if(level <= 2) std::cerr << "[" << level << "][" << tag << "]: " << message << "\n";
}

__forceinline__ __device__ uint32_t hash_func(uint32_t k) {
    k ^= k >> 16;
    k *= 0x85ebca6b;
    k ^= k >> 13;
    k *= 0xc2b2ae35;
    k ^= k >> 16;
    return k;
}
__global__ void build_map_kernel( uint32_t* keys, uint32_t* vals, uint32_t n, uint32_t* map_keys, uint32_t* map_vals, uint32_t cap, uint32_t* debug_fail_count) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    uint32_t key = keys[idx];
    uint32_t val = vals[idx];

    if (key == SENTINEL_EMPTY) return; 

    // Murmur3 Hash
    uint32_t k = hash_func(key);

    uint32_t slot = __umulhi(k,cap);

    for (int i = 0; i < MAX_PROBES; ++i) { 
        
        uint32_t old = atomicCAS(&map_keys[slot], SENTINEL_EMPTY, key);
        
        if (old == SENTINEL_EMPTY || old == key) {
            map_vals[slot] = val; 
            return; 
        }

        slot = (slot + 1) % cap;
    }

    atomicAdd(debug_fail_count, 1);
}


__global__ void find_kernel_cuda_optimized(
    const uint32_t* __restrict__ input_keys,
    uint32_t* __restrict__ output_values,
    const uint32_t num_queries,
    const uint4* __restrict__ map_slots,
    const uint32_t* __restrict__ map_values,
    const uint32_t capacity
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_queries) return;

    uint32_t search_key = input_keys[tid];
    uint32_t hash = hash_func(search_key);
    
    uint32_t slot = __umulhi(hash, capacity);

    uint32_t vec_capacity = capacity >> 2; 
    uint32_t vec_slot = slot >> 2;         
    uint32_t offset_in_vec = slot & 3;    

    uint32_t result = SENTINEL_EMPTY;

    uint4 curr_packet = map_slots[vec_slot];

    if (offset_in_vec <= 0) {
        if (curr_packet.x == SENTINEL_EMPTY) goto done;
        if (curr_packet.x == search_key) { result = map_values[vec_slot * 4 + 0]; goto done; }
    }
    if (offset_in_vec <= 1) {
        if (curr_packet.y == SENTINEL_EMPTY) goto done;
        if (curr_packet.y == search_key) { result = map_values[vec_slot * 4 + 1]; goto done; }
    }
    if (offset_in_vec <= 2) {
        if (curr_packet.z == SENTINEL_EMPTY) goto done;
        if (curr_packet.z == search_key) { result = map_values[vec_slot * 4 + 2]; goto done; }
    }
    {
        if (curr_packet.w == SENTINEL_EMPTY) goto done;
        if (curr_packet.w == search_key) { result = map_values[vec_slot * 4 + 3]; goto done; }
    }

    
    vec_slot++;
    if (vec_slot >= vec_capacity) vec_slot = 0;
    curr_packet = map_slots[vec_slot];

    #pragma unroll 8
    for (int i = 0; i < 2000000000; ++i) { 

        uint32_t next_vec_slot = vec_slot + 1;
        if (next_vec_slot >= vec_capacity) next_vec_slot = 0;
        
        uint4 next_packet = map_slots[next_vec_slot];

        uint32_t match_mask = 0;
        if (curr_packet.x == search_key) match_mask |= 1;
        if (curr_packet.y == search_key) match_mask |= 2;
        if (curr_packet.z == search_key) match_mask |= 4;
        if (curr_packet.w == search_key) match_mask |= 8;

        if (match_mask) {
            int lane = __ffs(match_mask) - 1;
            result = map_values[vec_slot * 4 + lane];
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
    output_values[tid] = result;

}

int main(int argc,char**argv) {
	
    if(argc<3){
    	std::cout<<"Usage: "<<argv[0]<<" <Number> <Full_Percent>"<<std::endl;

    }
    const uint32_t CAP = std::atoi(argv[1]);
    const uint32_t N =  (float)1+std::atof(argv[2])*CAP;


    std::cout << "--- SELF-CONTAINED BENCHMARK ---" << std::endl;
    std::cout << "Items: " << N << " | Capacity: " << CAP << std::endl;

    std::vector<uint32_t> h_keys(N), h_vals(N), h_queries(N);
    std::mt19937 rng(1234);
    std::uniform_int_distribution<uint32_t> dist(1, 0xFFFFFFF0);
//    for(uint32_t i=0; i<N; i++) {
//       h_keys[i] = dist(rng); 
//        h_vals[i] = i;
//        h_queries[i] = h_keys[i];
//    }

 uint32_t prime_stride = 2654435761u; 
uint32_t offset = 0u;

for(size_t i = 0; i < N; ++i) {
    h_keys[i] = i;
    h_vals[i]=i;
    h_queries[i]=h_keys[i];
}
    std::shuffle(h_queries.begin(), h_queries.end(), rng);

    uint32_t *debug_fail_count;
    uint32_t *d_keys, *d_vals, *d_map_k, *d_map_v, *d_queries, *d_out;
    CUDA_CHECK(cudaMalloc(&d_keys, N * 4));
    CUDA_CHECK(cudaMalloc(&d_vals, N * 4));
    CUDA_CHECK(cudaMalloc(&d_map_k, CAP * 4));
    CUDA_CHECK(cudaMalloc(&d_map_v, CAP * 4));
    CUDA_CHECK(cudaMalloc(&d_queries, N * 4));
    CUDA_CHECK(cudaMalloc(&d_out, N * 4));
    CUDA_CHECK(cudaMalloc(&debug_fail_count,4));

    CUDA_CHECK(cudaMemcpy(d_keys, h_keys.data(), N*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vals, h_vals.data(), N*4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_queries, h_queries.data(), N*4, cudaMemcpyHostToDevice));
    
    CUDA_CHECK(cudaMemset(d_map_k, 0xFF, CAP * 4)); 
    CUDA_CHECK(cudaMemset(debug_fail_count, 0, sizeof(uint32_t)));
    int blockSize = 256;
    int numBlocks = (N + blockSize - 1) / blockSize;
    build_map_kernel<<<numBlocks, blockSize>>>(d_keys, d_vals, N, d_map_k, d_map_v, CAP,debug_fail_count);
    CUDA_CHECK(cudaDeviceSynchronize());

    MapParams h_params;
    h_params.input_keys = d_queries;
    h_params.output_values = d_out;
    h_params.num_queries = N;
    h_params.map_slots = d_map_k;
    h_params.map_values = d_map_v;
    h_params.capacity = CAP;
    MapParams* d_params;
    CUDA_CHECK(cudaMalloc(&d_params, sizeof(MapParams)));
    CUDA_CHECK(cudaMemcpy(d_params, &h_params, sizeof(MapParams), cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    float t_base=0;
    cudaEventCreate(&start); cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    find_kernel_cuda_optimized<<<numBlocks, blockSize>>>(d_queries, d_out, N, (uint4*)d_map_k, d_map_v, CAP);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaError_t launchErr = cudaGetLastError();
    if (launchErr != cudaSuccess) {
        printf("Baseline Launch Failed: %s\n", cudaGetErrorString(launchErr));
    }
    cudaEventElapsedTime(&t_base, start, stop);
    std::cout << ">> Baseline Time: " << t_base << " ms" << std::endl;
    
    OPTIX_CHECK(optixInit());
    OptixDeviceContext context;
    OptixDeviceContextOptions opts = {};
    opts.logCallbackFunction = &context_log_cb;
    opts.logCallbackLevel = 3;
    OPTIX_CHECK(optixDeviceContextCreate(0, &opts, &context));

    std::ifstream ptx_in("ser_map.ptx");
    if(!ptx_in) { std::cerr << "PTX NOT FOUND\n"; return 1; }
    std::string ptx((std::istreambuf_iterator<char>(ptx_in)), std::istreambuf_iterator<char>());

    OptixModuleCompileOptions m_opts = {};
    m_opts.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    m_opts.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
    
    OptixPipelineCompileOptions p_opts = {};
    p_opts.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
    p_opts.pipelineLaunchParamsVariableName = "params";
    p_opts.numPayloadValues = 0;
    p_opts.numAttributeValues = 0;
    
    OptixModule module;
    char log[2048]; size_t log_sz = sizeof(log);
    OPTIX_CHECK(optixModuleCreate(context, &m_opts, &p_opts, ptx.c_str(), ptx.size(), log, &log_sz, &module));

    OptixProgramGroup groups[2];
    OptixProgramGroupDesc pg_desc[2] = {};
    pg_desc[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    pg_desc[0].raygen.module = module;
    pg_desc[0].raygen.entryFunctionName = "__raygen__find_ser_v7";
   // std::cout<<"Testing: "<<pg_desc[0].raygen.entryFunctionName<<std::endl;
    
    pg_desc[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    pg_desc[1].miss.module = module;
    pg_desc[1].miss.entryFunctionName = "__miss__ms";

    OptixProgramGroupOptions pg_opts = {};
    OPTIX_CHECK(optixProgramGroupCreate(context, pg_desc, 2, &pg_opts, log, &log_sz, groups));

    OptixPipeline pipeline;
    OptixPipelineLinkOptions l_opts = {};
    l_opts.maxTraceDepth = 0;
    OPTIX_CHECK(optixPipelineCreate(context, &p_opts, &l_opts, groups, 2, log, &log_sz, &pipeline));
    OptixStackSizes stack_sizes = {};
    optixPipelineSetStackSize(pipeline,0,0,0,1);

    struct SbtRecord { __align__(OPTIX_SBT_RECORD_ALIGNMENT) char header[OPTIX_SBT_RECORD_HEADER_SIZE]; };
    SbtRecord h_sbt[2];
    optixSbtRecordPackHeader(groups[0], &h_sbt[0]);
    optixSbtRecordPackHeader(groups[1], &h_sbt[1]);
    
    void* d_sbt;
    CUDA_CHECK(cudaMalloc(&d_sbt, sizeof(h_sbt)));
    CUDA_CHECK(cudaMemcpy(d_sbt, h_sbt, sizeof(h_sbt), cudaMemcpyHostToDevice));

    OptixShaderBindingTable sbt = {};
    sbt.raygenRecord = (CUdeviceptr)d_sbt;
    sbt.missRecordBase = (CUdeviceptr)((char*)d_sbt + sizeof(SbtRecord));
    sbt.missRecordStrideInBytes = sizeof(SbtRecord);
    sbt.missRecordCount = 1;
	
    float t_optix =0;
    CUDA_CHECK(cudaMemcpy(d_params, &h_params, sizeof(MapParams), cudaMemcpyHostToDevice));
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    OPTIX_CHECK(optixLaunch(pipeline, 0, (CUdeviceptr)d_params, sizeof(MapParams), &sbt, N, 1, 1));
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    cudaEventElapsedTime(&t_optix, start, stop);
    std::cout << ">> OptiX Time: " << t_optix << " ms" << std::endl;
    std::cout << "\n--- RESULTS ---" << std::endl;
    std::cout << "Baseline: " << t_base << " ms" << std::endl;
    std::cout << "OptiX SER: " << t_optix << " ms" << std::endl;
    std::cout << "Speedup: " << t_base / t_optix << "x" << std::endl;
    std::cout << "\n--- VERIFICATION & DEBUG ---" << std::endl;

    
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::cerr << "!!! FATAL: A kernel crashed or failed to launch previously: " 
                  << cudaGetErrorString(err) << " !!!" << std::endl;
    }


    std::vector<uint32_t> h_map_debug(CAP);
    CUDA_CHECK(cudaMemcpy(h_map_debug.data(), d_map_k, CAP * 4, cudaMemcpyDeviceToHost));
    
    size_t occupied_count = 0;
    for(auto x : h_map_debug) {
        if (x != SENTINEL_EMPTY) occupied_count++;
    }
    std::cout << "Map Occupancy: " << occupied_count << " / " << N 
              << " items (" << (100.0 * occupied_count / N) << "%)" << std::endl;

    if (occupied_count < N * 0.9) {
        std::cerr << "WARNING: Map build failed! Too many missing items." << std::endl;
    }
    

    std::vector<uint32_t> h_out_debug(N);
    CUDA_CHECK(cudaMemcpy(h_out_debug.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    
    size_t found_count = 0;
    for(size_t i=0; i<N; i++) {
        if (h_out_debug[i] != SENTINEL_EMPTY) found_count++;
    }
        uint32_t host_count = 0;
    CUDA_CHECK(cudaMemcpy(&host_count, debug_fail_count, sizeof(uint32_t),cudaMemcpyDeviceToHost));
    std::cout<<" fail count: " << host_count<<std::endl;
    std::cout << "OptiX Found:   " << found_count << " / " << N << " queries" << std::endl;
    std::cout << "Fail Rate: "<<(double)found_count/(N-host_count)<<std::endl;
    return 0;
    CUDA_CHECK(cudaMemcpy(h_out_debug.data(), d_out, N * 4, cudaMemcpyDeviceToHost));
    found_count = 0;
    for(auto x : h_out_debug) if (x != SENTINEL_EMPTY) found_count++;
    
    std::cout<<"test again??"<<std::endl;
    std::vector<uint32_t> h_verify(N);
    CUDA_CHECK(cudaMemcpy(h_verify.data(), d_out, N * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    
    size_t found_count_2 = 0;
    size_t error_count = 0;
    
    for(size_t i=0; i<N; i++) {
        
        if (h_verify[i] == SENTINEL_EMPTY) {
            if (error_count < 5) {
                std::cout << "MISSING at index " << i << "! Query Key: " << h_queries[i] << std::endl;
            }
            error_count++;
        } else {
            found_count_2++;
        }
    }
    
    std::cout << "Total Found: " << found_count_2 << " / " << N << " (" << (100.0*found_count_2/N) << "%)" << std::endl;
    
    if (found_count_2 == N) {
        std::cout<<"testp assed"<<std::endl;
    } else {
        std::cout<<"test failed with "<<error_count<<" errors"<<std::endl;
    }
    return 0;
}
