#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 1048576
#define THREADS_PER_BLOCK 256
#define NUM_RUNS 100

__global__ void reductionKernel(const float *input, float *output)
{
    __shared__ float sharedData[THREADS_PER_BLOCK];

    int tid = threadIdx.x;
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    sharedData[tid] = input[index];

    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            sharedData[tid] += sharedData[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0)
    {
        output[blockIdx.x] = sharedData[0];
    }
}

int main()
{
    int blocks = N / THREADS_PER_BLOCK;

    size_t inputSize = N * sizeof(float);
    size_t outputSize = blocks * sizeof(float);

    float *h_input = (float*)malloc(inputSize);
    float *h_output = (float*)malloc(outputSize);

    float *d_input;
    float *d_output;

    for (int i = 0; i < N; i++)
    {
        h_input[i] = 1.0f;
    }

    cudaMalloc(&d_input, inputSize);
    cudaMalloc(&d_output, outputSize);

    cudaMemcpy(d_input, h_input, inputSize, cudaMemcpyHostToDevice);

    reductionKernel<<<blocks, THREADS_PER_BLOCK>>>(d_input, d_output);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    for (int i = 0; i < NUM_RUNS; i++)
    {
        reductionKernel<<<blocks, THREADS_PER_BLOCK>>>(d_input, d_output);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float totalMilliseconds = 0.0f;
    cudaEventElapsedTime(&totalMilliseconds, start, stop);

    float avgMilliseconds = totalMilliseconds / NUM_RUNS;

    cudaMemcpy(h_output, d_output, outputSize, cudaMemcpyDeviceToHost);

    float finalSum = 0.0f;
    for (int i = 0; i < blocks; i++)
    {
        finalSum += h_output[i];
    }

    printf("Parallel Reduction Benchmark\n");
    printf("Elements processed : %d\n", N);
    printf("Average Kernel Time: %.6f ms\n", avgMilliseconds);
    printf("Final Sum          : %.1f\n", finalSum);
    printf("Expected           : %d\n", N);

    //reduction.json
    double flops = (double)(N - 1); // N-1 adds
    double bytesMoved = (double)(N + blocks) * sizeof(float); // read input + write partials
    double arithmeticIntensity = flops / bytesMoved;
    double effectiveGBs = (bytesMoved / (avgMilliseconds / 1000.0)) / 1e9;

    FILE *fp = fopen("results/reduction.json",
    "w");
    if (fp != NULL)
    {
        fprintf(fp,
        "{\n"
            "  \"kernel\": \"reduction\",\n"
            "  \"metric\": \"GB/s\",\n"
            "  \"N\": %d,\n"
            "  \"blocks\": %d,\n"
            "  \"time_ms\": %.6f,\n"
            "  \"performance\": %.6f,\n"
            "  \"flops\": %.0f,\n"
            "  \"bytes_moved\": %.0f,\n"
            "  \"arithmetic_intensity\": %.6f,\n"
            "  \"final_sum\": %.1f\n"
            "}\n",
            N,
            blocks,
            avgMilliseconds,
            effectiveGBs,
            flops,
            bytesMoved,
            arithmeticIntensity,
            finalSum
        );
        fclose(fp);
    }    

    cudaFree(d_input);
    cudaFree(d_output);

    free(h_input);
    free(h_output);

    return 0;
}