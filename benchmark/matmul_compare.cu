#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 256
#define TILE_SIZE 16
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

__global__ void matMulTiled(const float *A, const float *B, float *C, int n)
{
    __shared__ float tile_A[TILE_SIZE][TILE_SIZE];
    __shared__ float tile_B[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    float sum = 0.0f;

    for (int tile = 0; tile < (n + TILE_SIZE - 1) / TILE_SIZE; tile++)
    {
        int tiledColA = tile * TILE_SIZE + threadIdx.x;
        int tiledRowB = tile * TILE_SIZE + threadIdx.y;

        if (row < n && tiledColA < n)
            tile_A[threadIdx.y][threadIdx.x] = A[row * n + tiledColA];
        else
            tile_A[threadIdx.y][threadIdx.x] = 0.0f;

        if (tiledRowB < n && col < n)
            tile_B[threadIdx.y][threadIdx.x] = B[tiledRowB * n + col];
        else
            tile_B[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE_SIZE; k++)
        {
            sum += tile_A[threadIdx.y][k] * tile_B[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < n && col < n)
    {
        C[row * n + col] = sum;
    }
}

double computeGFLOPS(float avgMilliseconds)
{
    double operations = 2.0 * N * N * N;
    return (operations / (avgMilliseconds / 1000.0)) / 1e9;
}

float benchmarkNative(const float *d_A, const float *d_B, float *d_C)
{
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (N + threadsPerBlock.y - 1) / threadsPerBlock.y);

    matMulNative<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < NUM_RUNS; i++)
    {
        matMulNative<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float totalMilliseconds = 0.0f;
    cudaEventElapsedTime(&totalMilliseconds, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return totalMilliseconds / NUM_RUNS;
}

float benchmarkTiled(const float *d_A, const float *d_B, float *d_C)
{
    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((N + TILE_SIZE - 1) / TILE_SIZE,
                       (N + TILE_SIZE - 1) / TILE_SIZE);

    matMulTiled<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < NUM_RUNS; i++)
    {
        matMulTiled<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float totalMilliseconds = 0.0f;
    cudaEventElapsedTime(&totalMilliseconds, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return totalMilliseconds / NUM_RUNS;
}

int main()
{
    size_t size = N * N * sizeof(float);

    float *A = (float*)malloc(size);
    float *B = (float*)malloc(size);
    float *C = (float*)malloc(size);

    float *d_A, *d_B, *d_C;

    for (int i = 0; i < N * N; i++)
    {
        A[i] = 1.0f;
        B[i] = 1.0f;
        C[i] = 0.0f;
    }

    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    cudaMemcpy(d_A, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, size, cudaMemcpyHostToDevice);

    float nativeMs = benchmarkNative(d_A, d_B, d_C);
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
    float nativeCheck = C[0];

    float tiledMs = benchmarkTiled(d_A, d_B, d_C);
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);
    float tiledCheck = C[0];

    double nativeGFLOPS = computeGFLOPS(nativeMs);
    double tiledGFLOPS = computeGFLOPS(tiledMs);
    double speedup = nativeMs / tiledMs;

    printf("Matrix Multiplication Kernel Comparison\n");
    printf("Matrix Size: %d x %d\n\n", N, N);

    printf("%-12s %-16s %-12s %-12s\n", "Kernel", "Avg Time (ms)", "GFLOPS", "C[0]");
    printf("------------------------------------------------------------\n");
    printf("%-12s %-16.6f %-12.2f %-12.1f\n", "Naive", nativeMs, nativeGFLOPS, nativeCheck);
    printf("%-12s %-16.6f %-12.2f %-12.1f\n", "Tiled", tiledMs, tiledGFLOPS, tiledCheck);

    printf("\nSpeedup (Tiled vs Naive): %.2fx\n", speedup);
    printf("Expected C[0]: %.1f\n", (float)N);

    //matmul_compare.json
    FILE *fp = fopen("results/matmul_compare.json", "w");
    if (fp != NULL)
    {
        fprintf(fp,
        "{\n"
            "  \"kernel\": \"matmul_compare\",\n"
            "  \"matrix_size\": %d,\n"
            "  \"tile_size\": %d,\n"
            "  \"naive_time_ms\": %.6f,\n"
            "  \"naive_gflops\": %.6f,\n"
            "  \"naive_c0\": %.1f,\n"
            "  \"tiled_time_ms\": %.6f,\n"
            "  \"tiled_gflops\": %.6f,\n"
            "  \"tiled_c0\": %.1f,\n"
            "  \"speedup\": %.6f\n"
            "}\n",
            N,
            TILE_SIZE,
            nativeMs,
            nativeGFLOPS,
            nativeCheck,
            tiledMs,
            tiledGFLOPS,
            tiledCheck,
            speedup
        );
        fclose(fp);
    }    

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    free(A);
    free(B);
    free(C);

    return 0;
}
