#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define N 256
#define TILE_SIZE 16
#define NUM_RUNS 100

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

    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((N + TILE_SIZE - 1) / TILE_SIZE,
                       (N + TILE_SIZE - 1) / TILE_SIZE);

    // Warm-up
    matMulTiled<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaDeviceSynchronize();

    // CUDA events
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

    float avgMilliseconds = totalMilliseconds / NUM_RUNS;

    // Copy one result back
    cudaMemcpy(C, d_C, size, cudaMemcpyDeviceToHost);

    // Compute GFLOPS
    double operations = 2.0 * N * N * N;
    double gflops = (operations / (avgMilliseconds / 1000.0)) / 1e9;

    printf("Tiled Matrix Multiplication Benchmark\n");
    printf("Matrix Size        : %d x %d\n", N, N);
    printf("Average Kernel Time: %.6f ms\n", avgMilliseconds);
    printf("GFLOPS             : %.2f\n", gflops);
    printf("Sample output C[0] : %.1f\n", C[0]);
    printf("Expected value     : %.1f\n", (float)N);

    //matmul_tiled.json
    double flops = 2.0 * N * N * N;
    double bytesMoved =
        ((2.0 * N * N * N) / TILE_SIZE + (double)N * N) * sizeof(float);
    // simplified global-memory traffic estimate for tiled matmul:
    // loads of A and B tiles + final C writes

    double arithmeticIntensity = flops / bytesMoved;

    FILE *fp = fopen("results/matmul_tiled.json",
    "w");
    if (fp != NULL)
    {
        fprintf(fp,
        "{\n"
            "  \"kernel\": \"matmul_tiled\",\n"
            "  \"metric\": \"GFLOPS\",\n"
            "  \"N\": %d,\n"
            "  \"tile_size\": %d,\n"
            "  \"time_ms\": %.6f,\n"
            "  \"performance\": %.6f,\n"
            "  \"flops\": %.0f,\n"
            "  \"bytes_moved\": %.0f,\n"
            "  \"arithmetic_intensity\": %.6f,\n"
            "  \"c0\": %.1f\n"
            "}\n",
            N,
            TILE_SIZE,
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