#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define INPUT_H 8
#define INPUT_W 8
#define KERNEL_SIZE 3

__global__ void conv2d_naive(const float *input, const float *kernel_w, float *output,
                              int input_h, int input_w, int kernel_size)
{
    int out_col = blockIdx.x * blockDim.x + threadIdx.x;
    int out_row = blockIdx.y * blockDim.y + threadIdx.y;
    int out_h = input_h - kernel_size + 1;
    int out_w = input_w - kernel_size + 1;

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

    dim3 block(16, 16);
    dim3 grid((out_w + 15) / 16, (out_h + 15) / 16);

    conv2d_naive<<<grid, block>>>(d_input, d_kernel, d_output, input_h, input_w, kernel_size);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, out_h * out_w * sizeof(float), cudaMemcpyDeviceToHost);

    float expected = (float)(kernel_size * kernel_size);
    printf("Naive Conv2D (valid padding)\n");
    printf("Input: %dx%d  Kernel: %dx%d  Output: %dx%d\n",
           input_h, input_w, kernel_size, kernel_size, out_h, out_w);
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
