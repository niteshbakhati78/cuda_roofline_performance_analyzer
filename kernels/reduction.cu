#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 1024
#define THREADS_PER_BLOCK 256

__global__ void reductionKernel(const float *input, float *output)
{
  __shared__ float sharedData[THREADS_PER_BLOCK];
  int tid = threadIdx.x;
  int index = blockIdx.x + threadIdx.x;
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

    float *d_input, *d_output;

    for (int i = 0; i < N; i++)
    {
        h_input[i] = 1.0f;
    }

    cudaMalloc((void**)&d_input, inputSize);
    cudaMalloc((void**)&d_output, outputSize);

    cudaMemcpy(d_input, h_input, inputSize, cudaMemcpyHostToDevice);

    reductionKernel<<<blocks, THREADS_PER_BLOCK>>>(d_input, d_output);

    cudaMemcpy(h_output, d_output, outputSize, cudaMemcpyDeviceToHost);

    float finalSum = 0.0f;
    for (int i = 0; i < blocks; i++)
    {
        finalSum += h_output[i];
    }

    printf("Reduction Result\n");
    printf("Final Sum : %.1f\n", finalSum);
    printf("Expected  : %d\n", N);

    cudaFree(d_input);
    cudaFree(d_output);

    free(h_input);
    free(h_output);

    return 0;
}
