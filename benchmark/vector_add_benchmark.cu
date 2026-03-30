#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N (1 << 20) // 1,048,576 elements

__global__ void vectorAdd(const float *A, const float *B, float *C, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N)
  {
    C[i] = A[i] + B[i];
  }
}

int main()
{
  float *A, *B, *C;
  float *d_A, *d_B, *d_C;

  size_t size = N * sizeof(float);

  //Allocate CPU memory
  A = (float*)malloc(size);
  B = (float*)malloc(size);
  C = (float*)malloc(size);

  //Initialize input arrays
  for (int i=0; i< N; i++)
  {
    A[i] = (float)i;
    B[i] = (float)(2*i);
    C[i] = 0.0f;
  }

  //Allocate GPU memory
  cudaMalloc((void**)&d_A, size);
  cudaMalloc((void**)&d_B, size);
  cudaMalloc((void**)&d_C, size);

  //Copy input data from CPU to GPU
  cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

  int threads = 256;
  int blocks = (N + threads -1) / threads;

  //CUDA events for timing
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  // Start timer
  cudaEventRecord(start);

  // Launch kernel
  vectorAdd<<<blocks, threads>>>(d_A,d_B,d_C,N);

  //Stop Timer
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float milliseconds = 0.0f;
  cudaEventElapsedTime(&milliseconds, start, stop);

  // Copy result back from GPU to CPU
  cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);

  // Check a few values
  printf("Sample results:\n");
  for (int i=0; i<10; i++ )
  {
    printf("%.1f + %.1f = %.1f\n", A[i], B[i], C[i]);
  }

  //Compute effective bandwidth
  double bytesMoved = 3.0 * N * sizeof(float); // read A + read B + write C
  double bandwidthGBs = (bytesMoved / (milliseconds / 1000.0)) / 1e9;
  printf("Elements           : %d\n", N);
  printf("Kernel Time        : %.6f ms\n", milliseconds);
  printf("Effective Bandwidth: %.2f GB/s\n", bandwidthGBs);


  // vector_add.json
  double flops = (double)N;                         // 1 add per element
  //double bytesMoved = 3.0 * N * sizeof(float);     // read A + read B + write C
  double arithmeticIntensity = flops / bytesMoved;

  FILE *fp = fopen("results/vector_add.json", "w");
  if (fp != NULL)
  {
      fprintf(fp,
          "{\n"
          "  \"kernel\": \"vector_add\",\n"
          "  \"metric\": \"GB/s\",\n"
          "  \"N\": %d,\n"
          "  \"time_ms\": %.6f,\n"
          "  \"performance\": %.6f,\n"
          "  \"flops\": %.0f,\n"
          "  \"bytes_moved\": %.0f,\n"
          "  \"arithmetic_intensity\": %.6f\n"
          "}\n",
          N,
          milliseconds,      // use your average kernel time variable
          bandwidthGBs,         // use your measured GB/s variable
          flops,
          bytesMoved,
          arithmeticIntensity
      );
      fclose(fp);
  }
  // Cleanup
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  free(A);
  free(B);
  free(C);
  return 0;

}
 