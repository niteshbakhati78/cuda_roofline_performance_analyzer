#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 4
#define TILE_SIZE 2

__global__ void matMulTiled(const float *A, const float *B, float *C, int n)
{
  __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
  __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

  int row = blockIdx.y * TILE_SIZE + threadIdx.y;
  int col = blockIdx.x * TILE_SIZE + threadIdx.x;

  float sum = 0.0f;
  for(int tile = 0; tile < (n + TILE_SIZE -1)/ TILE_SIZE; tile++)
  {
    int tiledColA = tile * TILE_SIZE + threadIdx.x;
    int tiledRowB = tile * TILE_SIZE + threadIdx.y;

    if(row < n && tiledColA < n)
    {
      tile_A[threadIdx.y][threadIdx.x] = A[row * n + tiledColA];
    }
    else
      tile_A[threadIdx.y][threadIdx.x] = 0.0f;

    if(tiledRowB < n && col < n)
    {
      tile_B[threadIdx.y][threadIdx.x] = B[tiledRowB * n + col];
    }
    else
      tile_B[threadIdx.y][threadIdx.x] = 0.0f;

    __syncthreads();

    for(int k = 0; k < TILE_SIZE; k++)
    {
      sum += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
    }
    __syncthreads();
  }
  if(row < n && col < n)
  {
    C[row * n + col] = sum;
  }

}

void printMatrix(const float *M, int n, const char *name)
{
  printf("%s =\n", name);
  for (int i = 0; i< n; i++)
  {
    for (int j = 0; j < n; j++)
    {
      printf("%6.1f", M[i * n + j]);
    }
    printf("\n");
  }
  printf("\n");
}

int main()
{
  size_t size = N * N * sizeof(float);
  float A[N * N], B[N* N], C[N * N];
  float *d_A, *d_B, *d_C;

  for(int i = 0; i < N*N; i++)
  {
    A[i] = (float)(i + 1);
    B[i] = (float)(i + 1);
    C[i] = 0.0f;
  }

  cudaMalloc((void**)&d_A, size);
  cudaMalloc((void**)&d_B, size);
  cudaMalloc((void**)&d_C, size);

  cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

  dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
  dim3 blocksPerGrid((N + TILE_SIZE - 1) / TILE_SIZE,(N + TILE_SIZE - 1) / TILE_SIZE);

  matMulTiled<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

  cudaDeviceSynchronize();

  cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);

  printMatrix(A, N, "A");
  printMatrix(B, N, "B");
  printMatrix(C, N, "C = A x B (Tiled)");

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_C);

  return 0;
}
