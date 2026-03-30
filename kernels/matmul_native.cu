 #include <stdio.h>
 #include <stdlib.h>
 #include <cuda_runtime.h>
 
 #define N 4
 
 __global__ void matMulNative(const float *A, const float *B, float *C, int n)
 {
   int col = blockIdx.x * blockDim.x + threadIdx.x;
   int row = blockIdx.y * blockDim.y + threadIdx.y;
 
   if (row < n && col < n)
   {
     float sum = 0.0f;
     for (int k = 0; k < n; k++ )
     {
       sum += A[row*n + k] * B[k*n + col];
     }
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
   float A[N * N], B[N * N], C[N * N];
   float *d_A, *d_B, *d_C;
 
   // Initialize A and B
   for (int i = 0; i < N * N; i++)
   {
     A[i] = (float)(i + 1);
     B[i] = (float)(i + 1);
     C[i] = 0.0f;
 
   }
   //Allocate GPU memory
   cudaMalloc((void**)&d_A, size);
   cudaMalloc((void**)&d_B, size);
   cudaMalloc((void**)&d_C, size);
 
   // Copy input matrices to GPU
   cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
   cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);
 
   // 2D launch configuration
   dim3 threadsPerBlock(16, 16);
   dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,(N + threadsPerBlock.y - 1) / threadsPerBlock.y);
 
   // Launch kernel
   matMulNative<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
 
   cudaDeviceSynchronize();
 
   // Copy result back
   cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
 
   // Print matrices
   printMatrix(A, N, "A");
   printMatrix(B, N, "B");
   printMatrix(C, N, "C = A x B");
 
   // Free GPU memory
   cudaFree(d_A);
   cudaFree(d_B);
   cudaFree(d_C);
 
   return 0;
 

 
 
 }