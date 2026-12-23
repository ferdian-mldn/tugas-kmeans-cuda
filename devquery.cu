#include <cstdio>
#include <cuda_runtime.h>

int main() {
    int n = 0;
    cudaGetDeviceCount(&n);
    printf("Jumlah GPU: %d\n", n);
    for (int d = 0; d < n; ++d) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        printf("\nGPU %d: %s\n", d, p.name);
        printf("  Compute capability      : %d.%d\n", p.major, p.minor);
        printf("  Jumlah SM               : %d\n", p.multiProcessorCount);
        printf("  Global memory           : %.2f GB\n", p.totalGlobalMem / 1073741824.0);
        printf("  Shared memory per block : %zu KB\n", p.sharedMemPerBlock / 1024);
        printf("  Max threads per block   : %d\n", p.maxThreadsPerBlock);
        printf("  Max threads per SM      : %d\n", p.maxThreadsPerMultiProcessor);
        printf("  Ukuran warp             : %d\n", p.warpSize);
        printf("  Maks thread aktif total : %d\n",
               p.multiProcessorCount * p.maxThreadsPerMultiProcessor);
    }
    return 0;
}
