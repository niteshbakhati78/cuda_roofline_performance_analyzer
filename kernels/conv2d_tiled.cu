#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define INPUT_H 8
#define INPUT_W 8
#define KERNEL_SIZE 3
#define TILE_SIZE 4

// Each block loads a (TILE_SIZE + KERNEL_SIZE - 1)^2 patch (the halo region) into
// shared memory so every thread reads from SRAM rather than global memory.
__global__ void conv2d_tiled(const float *input, const float *kernel_w, float *output,
                              int input_h, int input_w, int kernel_size)
{
    extern __shared__ float s_input[];

    int tile_h     = blockDim.y + kernel_size - 1;
    int tile_w     = blockDim.x + kernel_size - 1;
    int block_row  = blockIdx.y * blockDim.y;
    int block_col  = blockIdx.x * blockDim.x;
    int out_h      = input_h - kernel_size + 1;
    int out_w      = input_w - kernel_size + 1;

    // Collaboratively load the halo-extended input patch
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

int main()
{
    int input_h = INPUT_H, input_w = INPUT_W;
    int kernel_size = KERNEL_SIZE;
    int out_h = input_h - kernel_size + 1;
    int out_w  = input_w - kernel_size + 1;

    float *h_input  = (float*)malloc(input_h * input_w * sizeof(float));
    float *h_kernel = (float*)malloc(kernel_size * kernel_size * sizeof(float));
    float *h_output = (float*)malloc(out_h * out_w * sizeof(float));

    for (int i = 0; i < input_h * input_w; i++)           h_input[i]  = 1.0f;
    for (int i = 0; i < kernel_size * kernel_size; i++)   h_kernel[i] = 1.0f;

    float *d_input, *d_kernel, *d_output;
    cudaMalloc((void**)&d_input,  input_h * input_w * sizeof(float));
    cudaMalloc((void**)&d_kernel, kernel_size * kernel_size * sizeof(float));
    cudaMalloc((void**)&d_output, out_h * out_w * sizeof(float));

    cudaMemcpy(d_input,  h_input,  input_h * input_w * sizeof(float),           cudaMemcpyHostToDevice);
    cudaMemcpy(d_kernel, h_kernel, kernel_size * kernel_size * sizeof(float),    cudaMemcpyHostToDevice);

    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid((out_w + TILE_SIZE - 1) / TILE_SIZE, (out_h + TILE_SIZE - 1) / TILE_SIZE);
    size_t smem = (size_t)(TILE_SIZE + kernel_size - 1) * (TILE_SIZE + kernel_size - 1) * sizeof(float);

    conv2d_tiled<<<grid, block, smem>>>(d_input, d_kernel, d_output, input_h, input_w, kernel_size);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, out_h * out_w * sizeof(float), cudaMemcpyDeviceToHost);

    float expected = (float)(kernel_size * kernel_size);
    printf("Tiled Conv2D (shared-memory halo loading, valid padding)\n");
    printf("Input: %dx%d  Kernel: %dx%d  Output: %dx%d  Tile: %dx%d\n",
           input_h, input_w, kernel_size, kernel_size, out_h, out_w, TILE_SIZE, TILE_SIZE);
    printf("Expected output[0][0]: %.1f\n", expected);
    printf("Actual   output[0][0]: %.1f\n", h_output[0]);
    printf("Status: %s\n", (h_output[0] == expected) ? "PASS" : "FAIL");

    cudaFree(d_input);
    cudaFree(d_kernel);
    cudaFree(d_output);
    free(h_input);
    free(h_kernel);
    free(h_output);

    return 0;
}
