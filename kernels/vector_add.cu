#include <stdio.h>
#include <cuda_runtime.h>
#define N 16

__global__ void vectorAdd(float *A, float *B, float *C, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        C[i] = A[i] + B[i];
    }
}

int main()
{
    float A[N], B[N], C[N];
    float *d_A, *d_B, *d_C;

    // Initialize vectors
    for(int i=0; i < N; i++)
    {
        A[i] = i;
        B[i] = i*2;
    }

    // allocate GPU memory
    cudaMalloc((void**)&d_A, N*sizeof(float));
    cudaMalloc((void**)&d_B, N*sizeof(float));
    cudaMalloc((void**)&d_C, N*sizeof(float));

    // copy data CPU -> GPU
    cudaMemcpy(d_A, A, N*sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N*sizeof(float), cudaMemcpyHostToDevice);

    // launch kernel
   
    int threads = 256;
    int blocks = (N + threads - 1) / threads;
    vectorAdd<<<blocks, threads>>>(d_A,d_B,d_C,N);


    cudaDeviceSynchronize();

    // copy GPU -> CPU
    cudaMemcpy(C, d_C, N*sizeof(float), cudaMemcpyDeviceToHost);

    // print result
    for(int i=0; i < N; i++)
    {
        printf("%f + %f = %f\n", A[i], B[i], C[i]);
    }
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}