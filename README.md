# Benchmarking OptiX Shader Execution Reordering on Concurrent Hash Maps

**An architectural investigation into the efficacy of Shader Execution Reordering (SER) for alleviating memory divergence in randomized workloads.**

## Overview

This project explores the application of **NVIDIA OptiX Shader Execution Reordering (SER)**, a technology traditionally used for Ray Tracing,to a general-purpose computing problem: **Concurrent Hash Maps**.

Concurrent Hash Maps suffer from inherent **memory divergence**. As threads traverse collision chains, they access random memory addresses, breaking memory coalescing and causing significant **Long Scoreboard Stalls** (DRAM latency). This project implements a custom OptiX kernel to test if on-the-fly thread reordering can restore memory coherence and improve insertion throughput compared to standard CUDA and NVIDIA's **CuCollections** library.

## The Hypothesis

Shader Execution Reordering (SER) allows the GPU to pause threads and reorder them into execution groups based on a key.

* **Hypothesis:** By using the "Target Hash Bucket" as the sorting key, threads accessing nearby memory addresses can be grouped together.
* **Goal:** Increase L1/L2 cache hit rates and reduce DRAM stalls during high-collision insertion phases.

## Implementations

Three distinct approaches were benchmarked on an **NVIDIA L40 (Ada Lovelace)**:

1. **Unbounded CUDA (Baseline):** A custom "brute force" kernel using Vectorized Linear Probing (VLP) and Cooperative Groups. It prioritizes instruction throughput over coherence.
2. **CuCollections (cuco::static_map):** NVIDIA's state-of-the-art open-source hash map library. It utilizes a probing scheme with high metadata overhead.
3. **Unbounded SER (Experimental):** A custom OptiX pipeline where threads calculate a hash, and `optixReorder` sorts them spatially before they attempt the find.

## Performance Analysis

![image](Figures/graph1_ser_vs_cuco.png)
![image](Figures/graph2_ser_vs_cuda_pct.png)

### Key Findings

Contrary to the initial hypothesis, the **Standard Unbounded CUDA** implementation outperformed both SER and CuCollections.

* **CuCollections Overhead:** While robust, `cuco` exhibited significantly higher L1 utilization (indicative of thrashing) and 100% higher device memory traffic compared to the custom kernels. This resulted in performance degradation at high load factors, leading to timeouts at 1B capacity.
* **Latency Bound:** Nsight Compute profiling revealed that while SER reduced some divergence, the kernel remained **Latency Bound**. The sorting network added instruction latency that could not be hidden by the lightweight insertion logic.

## Architecture & Methodology

The project implements a Vectorial Linear Probing (**VPL**) strategy adapted for the OptiX pipeline:

1. **Ray Generation:** Threads are generated and compute the hash H(k) of their key.
2. **Reorder:** The intrinsic `optixReorder` takes H(k) as the "hit group" identifier.
3. **Shade:**
   * Threads are grouped so that a Warp contains threads accessing similar Memory Regions.
   * Coalesced  operations are attempted.
   * On collision, threads calculate the next linear probe index and loop back.

## Run

To run:

```
./benchmark <size> <0.X fullness>
```
