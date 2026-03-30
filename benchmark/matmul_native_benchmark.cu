#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 256
#define NUM_RUNS 100

__global__ void matMulNative(const float *A, const float *B, float *C, int n)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < n && col < n)
    {
        float sum = 0.0f;

        for (int k = 0; k < n; k++)
        {
            sum += A[row * n + k] * B[k * n + col];
        }

        C[row * n + col] = sum;
    }
}

int main()
{
    size_t size = N * N * sizeof(float);

    float *A = (float*)malloc(size);
    float *B = (float*)malloc(size);
    float *C = (float*)malloc(size);

    float *d_A, *d_B, *d_C;

    // Initialize matrices
    for (int i = 0; i < N * N; i++)
    {
        A[i] = 1.0f;
        B[i] = 1.0f;
        C[i] = 0.0f;
    }

    // Allocate GPU memory
    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    // Copy CPU -> GPU
    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

    // 2D launch config
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (N + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Warm-up
    matMulNative<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    // CUDA timing events
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Start timing
    cudaEventRecord(start);

    for (int i = 0; i < NUM_RUNS; i++)
    {
        matMulNative<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    }

    // Stop timing
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float totalMilliseconds = 0.0f;
    cudaEventElapsedTime(&totalMilliseconds, start, stop);

    float avgMilliseconds = totalMilliseconds / NUM_RUNS;

    // Copy one result back for correctness check
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);

    // Compute GFLOPS
    double operations = 2.0 * N * N * N;
    double gflops = (operations / (avgMilliseconds / 1000.0)) / 1e9;

    // Print result
    printf("Naive Matrix Multiplication Benchmark\n");
    printf("Matrix Size        : %d x %d\n", N, N);
    printf("Average Kernel Time: %.6f ms\n", avgMilliseconds);
    printf("GFLOPS             : %.2f\n", gflops);

    // Simple correctness check
    printf("Sample output C[0] : %.1f\n", C[0]);
    printf("Expected value     : %.1f\n", (float)N);

    //matmul_native.json

    double flops = 2.0 * N * N * N;
    double bytesMoved = (2.0 * N * N * N + N * N) * sizeof(float);
    double arithmeticIntensity = flops / bytesMoved;

    FILE *fp = fopen("results/matmul_native.json",
        "w");
    if (fp != NULL)
    {
    fprintf(fp,
        "{\n"
        "  \"kernel\": \"matmul_native\",\n"
        "  \"metric\": \"GFLOPS\",\n"
        "  \"N\": %d,\n"
        "  \"time_ms\": %.6f,\n"
        "  \"performance\": %.6f,\n"
        "  \"flops\": %.0f,\n"
        "  \"bytes_moved\": %.0f,\n"
        "  \"arithmetic_intensity\": %.6f,\n"
        "  \"c0\": %.1f\n"
        "}\n",
        N,
        avgMilliseconds,
        gflops,
        flops,
        bytesMoved,
        arithmeticIntensity,
        C[
            0
        ]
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
