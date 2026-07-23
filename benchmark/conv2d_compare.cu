#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define INPUT_H   512
#define INPUT_W   512
#define TILE_SIZE 16
#define NUM_RUNS  100

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void conv2d_naive(const float *input, const float *kernel_w, float *output,
                              int input_h, int input_w, int kernel_size)
{
    int out_col = blockIdx.x * blockDim.x + threadIdx.x;
    int out_row = blockIdx.y * blockDim.y + threadIdx.y;
    int out_h   = input_h - kernel_size + 1;
    int out_w   = input_w - kernel_size + 1;

    if (out_row < out_h && out_col < out_w)
    {
        float sum = 0.0f;
        for (int kr = 0; kr < kernel_size; kr++)
            for (int kc = 0; kc < kernel_size; kc++)
                sum += input[(out_row + kr) * input_w + (out_col + kc)] *
                       kernel_w[kr * kernel_size + kc];
        output[out_row * out_w + out_col] = sum;
    }
}

// Each block loads a (TILE_SIZE + kernel_size - 1)^2 halo patch into shared
// memory so accesses to the input tile hit SRAM instead of global memory.
__global__ void conv2d_tiled(const float *input, const float *kernel_w, float *output,
                              int input_h, int input_w, int kernel_size)
{
    extern __shared__ float s_input[];

    int tile_h    = blockDim.y + kernel_size - 1;
    int tile_w    = blockDim.x + kernel_size - 1;
    int block_row = blockIdx.y * blockDim.y;
    int block_col = blockIdx.x * blockDim.x;
    int out_h     = input_h - kernel_size + 1;
    int out_w     = input_w - kernel_size + 1;

    for (int r = threadIdx.y; r < tile_h; r += blockDim.y)
        for (int c = threadIdx.x; c < tile_w; c += blockDim.x)
        {
            int in_row = block_row + r;
            int in_col = block_col + c;
            s_input[r * tile_w + c] = (in_row < input_h && in_col < input_w)
                                       ? input[in_row * input_w + in_col]
                                       : 0.0f;
        }
    __syncthreads();

    int out_row = block_row + threadIdx.y;
    int out_col = block_col + threadIdx.x;

    if (out_row < out_h && out_col < out_w)
    {
        float sum = 0.0f;
        for (int kr = 0; kr < kernel_size; kr++)
            for (int kc = 0; kc < kernel_size; kc++)
                sum += s_input[(threadIdx.y + kr) * tile_w + (threadIdx.x + kc)] *
                       kernel_w[kr * kernel_size + kc];
        output[out_row * out_w + out_col] = sum;
    }
}

// ---------------------------------------------------------------------------
// Benchmark helpers
// ---------------------------------------------------------------------------

float run_naive(const float *d_input, const float *d_kernel, float *d_output,
                int kernel_size)
{
    int out_h = INPUT_H - kernel_size + 1;
    int out_w = INPUT_W - kernel_size + 1;
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((out_w + TILE_SIZE - 1) / TILE_SIZE,
              (out_h + TILE_SIZE - 1) / TILE_SIZE);

    // warm-up
    conv2d_naive<<<grid, block>>>(d_input, d_kernel, d_output, INPUT_H, INPUT_W, kernel_size);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < NUM_RUNS; i++)
        conv2d_naive<<<grid, block>>>(d_input, d_kernel, d_output, INPUT_H, INPUT_W, kernel_size);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / NUM_RUNS;
}

float run_tiled(const float *d_input, const float *d_kernel, float *d_output,
                int kernel_size)
{
    int out_h = INPUT_H - kernel_size + 1;
    int out_w = INPUT_W - kernel_size + 1;
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((out_w + TILE_SIZE - 1) / TILE_SIZE,
              (out_h + TILE_SIZE - 1) / TILE_SIZE);
    size_t smem = (size_t)(TILE_SIZE + kernel_size - 1) *
                           (TILE_SIZE + kernel_size - 1) * sizeof(float);

    // warm-up
    conv2d_tiled<<<grid, block, smem>>>(d_input, d_kernel, d_output, INPUT_H, INPUT_W, kernel_size);
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < NUM_RUNS; i++)
        conv2d_tiled<<<grid, block, smem>>>(d_input, d_kernel, d_output, INPUT_H, INPUT_W, kernel_size);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / NUM_RUNS;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main()
{
    int ks_arr[3]  = {3, 5, 7};
    int num_configs = 3;

    float *h_input  = (float*)malloc(INPUT_H * INPUT_W * sizeof(float));
    float *h_kernel = (float*)malloc(7 * 7 * sizeof(float));   // sized for max 7x7

    for (int i = 0; i < INPUT_H * INPUT_W; i++) h_input[i]  = 1.0f;
    for (int i = 0; i < 7 * 7; i++)             h_kernel[i] = 1.0f;

    float *d_input, *d_kernel, *d_output;
    cudaMalloc((void**)&d_input,  INPUT_H * INPUT_W * sizeof(float));
    cudaMalloc((void**)&d_kernel, 7 * 7 * sizeof(float));
    cudaMalloc((void**)&d_output, INPUT_H * INPUT_W * sizeof(float));  // output always smaller

    cudaMemcpy(d_input,  h_input,  INPUT_H * INPUT_W * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel, 7 * 7 * sizeof(float),             cudaMemcpyHostToDevice);

    // Per-config results (plain arrays — no struct needed)
    float  naive_ms[3], tiled_ms[3];
    double flops[3], naive_bytes[3], tiled_bytes[3];
    double naive_ai[3], tiled_ai[3];
    double naive_gflops[3], tiled_gflops[3];
    double speedup[3];

    printf("2D Convolution Kernel Comparison (Valid Padding)\n");
    printf("Input: %dx%d  Tile: %dx%d  Runs: %d\n\n",
           INPUT_H, INPUT_W, TILE_SIZE, TILE_SIZE, NUM_RUNS);
    printf("%-6s  %-12s %-12s %-8s  %-10s %-10s  %-8s %-8s\n",
           "K", "Naive(ms)", "Tiled(ms)", "Speedup",
           "GFLOPS_N", "GFLOPS_T", "AI_N", "AI_T");
    printf("--------------------------------------------------------------------\n");

    for (int i = 0; i < num_configs; i++)
    {
        int ks    = ks_arr[i];
        int out_h = INPUT_H - ks + 1;
        int out_w = INPUT_W - ks + 1;

        naive_ms[i] = run_naive(d_input, d_kernel, d_output, ks);
        tiled_ms[i] = run_tiled(d_input, d_kernel, d_output, ks);

        // FLOPs: 2 * K^2 multiply-adds per output element
        flops[i] = 2.0 * ks * ks * out_h * out_w;

        // Naive bytes: K^2 input reads per output element + 1 write.
        // Filter weights (9-49 floats) are L2-cached after the first block — not counted as DRAM traffic.
        naive_bytes[i] = ((double)ks * ks * (double)out_h * out_w + (double)out_h * out_w)
                         * sizeof(float);

        // Tiled bytes: input read once into shared mem per element, output written once
        tiled_bytes[i] = ((double)INPUT_H * INPUT_W + (double)ks * ks + (double)out_h * out_w)
                         * sizeof(float);

        naive_ai[i]     = flops[i] / naive_bytes[i];
        tiled_ai[i]     = flops[i] / tiled_bytes[i];
        naive_gflops[i] = (flops[i] / (naive_ms[i] / 1000.0)) / 1e9;
        tiled_gflops[i] = (flops[i] / (tiled_ms[i] / 1000.0)) / 1e9;
        speedup[i]      = (double)naive_ms[i] / tiled_ms[i];

        printf("%-6d  %-12.4f %-12.4f %-8.2f  %-10.4f %-10.4f  %-8.4f %-8.4f\n",
               ks, naive_ms[i], tiled_ms[i], speedup[i],
               naive_gflops[i], tiled_gflops[i], naive_ai[i], tiled_ai[i]);
    }

    // ------------------------------------------------------------------
    // Write results/conv2d_compare.json
    // ------------------------------------------------------------------
    FILE *fp = fopen("results/conv2d_compare.json", "w");
    if (fp != NULL)
    {
        fprintf(fp, "{\n");
        fprintf(fp, "  \"kernel\": \"conv2d_compare\",\n");
        fprintf(fp, "  \"input_h\": %d,\n", INPUT_H);
        fprintf(fp, "  \"input_w\": %d,\n", INPUT_W);
        fprintf(fp, "  \"tile_size\": %d,\n", TILE_SIZE);
        fprintf(fp, "  \"num_runs\": %d,\n", NUM_RUNS);
        fprintf(fp, "  \"results\": [\n");

        for (int i = 0; i < num_configs; i++)
        {
            fprintf(fp, "    {\n");
            fprintf(fp, "      \"kernel_size\": %d,\n",       ks_arr[i]);
            fprintf(fp, "      \"naive_time_ms\": %.6f,\n",   naive_ms[i]);
            fprintf(fp, "      \"tiled_time_ms\": %.6f,\n",   tiled_ms[i]);
            fprintf(fp, "      \"speedup\": %.6f,\n",         speedup[i]);
            fprintf(fp, "      \"naive_gflops\": %.6f,\n",    naive_gflops[i]);
            fprintf(fp, "      \"tiled_gflops\": %.6f,\n",    tiled_gflops[i]);
            fprintf(fp, "      \"flops\": %.0f,\n",           flops[i]);
            fprintf(fp, "      \"naive_bytes\": %.0f,\n",     naive_bytes[i]);
            fprintf(fp, "      \"tiled_bytes\": %.0f,\n",     tiled_bytes[i]);
            fprintf(fp, "      \"naive_ai\": %.6f,\n",        naive_ai[i]);
            fprintf(fp, "      \"tiled_ai\": %.6f\n",         tiled_ai[i]);
            fprintf(fp, "    }%s\n", (i < num_configs - 1) ? "," : "");
        }

        fprintf(fp, "  ]\n");
        fprintf(fp, "}\n");
        fclose(fp);
        printf("\nWrote results to results/conv2d_compare.json\n");
    }
    else
    {
        printf("\nWARNING: could not open results/conv2d_compare.json for writing\n");
    }

    cudaFree(d_input);
    cudaFree(d_kernel);
    cudaFree(d_output);
    free(h_input);
    free(h_kernel);

    return 0;
}
