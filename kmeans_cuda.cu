#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>

using namespace std;

#define CK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error: %s (baris %d)\n", cudaGetErrorString(e), __LINE__); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

const int TPB = 256;
const int MAXIT = 100;
const int STOP_DIV = 10000; // berhenti jika changed <= n / 10000 (0.01%)

// ===================== 1. GPU NAIVE (Global atomicAdd) =====================
__global__ void assign_naive_kernel(const float* x, const float* y, int n,
                                    const float* cx, const float* cy, int K,
                                    int* label, int* changed, double* sse) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    float px = x[i], py = y[i];
    float best = FLT_MAX;
    int bk = 0;
    for (int k = 0; k < K; k++) {
        float dx = px - cx[k], dy = py - cy[k];
        float d = dx * dx + dy * dy;
        if (d < best) { best = d; bk = k; }
    }
    if (label[i] != bk) { label[i] = bk; atomicAdd(changed, 1); }
    atomicAdd(sse, (double)best);
}

__global__ void accumulate_naive_kernel(const float* x, const float* y, int n,
                                        const int* label,
                                        double* sx, double* sy, int* cnt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int k = label[i];
    atomicAdd(&sx[k], (double)x[i]);
    atomicAdd(&sy[k], (double)y[i]);
    atomicAdd(&cnt[k], 1);
}

// ===================== 2. GPU OPTIMASI (Shared Memory) =====================
__global__ void assign_shared_kernel(const float* x, const float* y, int n,
                                     const float* cx, const float* cy, int K,
                                     int* label, int* changed, double* sse) {
    extern __shared__ char smem[];
    double* s_sse     = (double*)smem;
    float*  s_cx      = (float*)(s_sse + blockDim.x);
    float*  s_cy      = s_cx + K;
    int*    s_changed = (int*)(s_cy + K);

    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;

    for (int k = tid; k < K; k += blockDim.x) {
        s_cx[k] = cx[k];
        s_cy[k] = cy[k];
    }
    __syncthreads();

    double my_sse = 0.0;
    int my_changed = 0;

    if (i < n) {
        float px = x[i], py = y[i];
        float best = FLT_MAX;
        int bk = 0;
        for (int k = 0; k < K; k++) {
            float dx = px - s_cx[k], dy = py - s_cy[k];
            float d = dx * dx + dy * dy;
            if (d < best) { best = d; bk = k; }
        }
        if (label[i] != bk) { label[i] = bk; my_changed = 1; }
        my_sse = (double)best;
    }

    s_sse[tid] = my_sse;
    s_changed[tid] = my_changed;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sse[tid]     += s_sse[tid + s];
            s_changed[tid] += s_changed[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(sse, s_sse[0]);
        atomicAdd(changed, s_changed[0]);
    }
}

__global__ void accumulate_shared_kernel(const float* x, const float* y, int n,
                                         const int* label, int K,
                                         double* sx, double* sy, int* cnt) {
    extern __shared__ char smem[];
    double* s_sx  = (double*)smem;
    double* s_sy  = s_sx + K;
    int*    s_cnt = (int*)(s_sy + K);

    int tid = threadIdx.x;
    int i   = blockIdx.x * blockDim.x + tid;

    for (int k = tid; k < K; k += blockDim.x) {
        s_sx[k] = 0.0; s_sy[k] = 0.0; s_cnt[k] = 0;
    }
    __syncthreads();

    if (i < n) {
        int k = label[i];
        atomicAdd(&s_sx[k], (double)x[i]);
        atomicAdd(&s_sy[k], (double)y[i]);
        atomicAdd(&s_cnt[k], 1);
    }
    __syncthreads();

    for (int k = tid; k < K; k += blockDim.x) {
        if (s_cnt[k] > 0) {
            atomicAdd(&sx[k], s_sx[k]);
            atomicAdd(&sy[k], s_sy[k]);
            atomicAdd(&cnt[k], s_cnt[k]);
        }
    }
}

// ===================== 3. CPU BASELINE =====================
double kmeansCPU(const vector<float>& x, const vector<float>& y, int K,
                 vector<float> cx, vector<float> cy, int& iters) {
    int n = (int)x.size();
    vector<int> label(n, -1);
    double sse = 0.0;
    iters = 0;
    while (iters < MAXIT) {
        iters++;
        vector<double> sx(K, 0.0), sy(K, 0.0);
        vector<int> cnt(K, 0);
        int changed = 0;
        sse = 0.0;
        for (int i = 0; i < n; i++) {
            float px = x[i], py = y[i];
            float best = FLT_MAX;
            int bk = 0;
            for (int k = 0; k < K; k++) {
                float dx = px - cx[k], dy = py - cy[k];
                float d = dx * dx + dy * dy;
                if (d < best) { best = d; bk = k; }
            }
            if (label[i] != bk) { label[i] = bk; changed++; }
            sse += (double)best;
            sx[bk] += (double)px; sy[bk] += (double)py; cnt[bk]++;
        }
        for (int k = 0; k < K; k++) {
            if (cnt[k] > 0) {
                cx[k] = (float)(sx[k] / cnt[k]);
                cy[k] = (float)(sy[k] / cnt[k]);
            }
        }
        if ((long long)changed * STOP_DIV <= n) break;
    }
    return sse;
}

bool parseRow(const string& raw, long long& id, string& reg, float& a, float& b) {
    string line = raw;
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
        line.pop_back();
    if (line.empty()) return false;

    stringstream ss(line);
    string sId, sReg, sX, sY;
    if (!getline(ss, sId, ',') || !getline(ss, sReg, ',') ||
        !getline(ss, sX, ',')  || !getline(ss, sY, ',')) return false;

    char *e0, *e1, *e2;
    long long vid = strtoll(sId.c_str(), &e0, 10);
    double vx = strtod(sX.c_str(), &e1);
    double vy = strtod(sY.c_str(), &e2);
    if (e0 == sId.c_str() || e1 == sX.c_str() || e2 == sY.c_str()) return false;

    id = vid; reg = sReg; a = (float)vx; b = (float)vy;
    return true;
}

struct GpuResult {
    int iters;
    double sse;
    float kernelMs;
    float totalMs;
    vector<float> cx, cy;
    vector<int> cnt;
    vector<int> labels;
};

GpuResult runGpuMode(bool useShared, bool verbose,
                     int n, int K, const vector<float>& cx0, const vector<float>& cy0,
                     float* d_x, float* d_y, int* d_label, float* d_cx, float* d_cy,
                     double* d_sx, double* d_sy, int* d_cnt,
                     int* d_changed, double* d_sse, bool fetchLabels) {
    GpuResult res;
    res.cx = cx0; res.cy = cy0; res.cnt.assign(K, 0);
    res.iters = 0; res.sse = 0.0; res.kernelMs = 0.0f; res.totalMs = 0.0f;

    int B = (n + TPB - 1) / TPB;
    size_t assignSmem = (size_t)TPB * sizeof(double) + (size_t)(2 * K) * sizeof(float)
                      + (size_t)TPB * sizeof(int);
    size_t accSmem    = (size_t)K * (2 * sizeof(double) + sizeof(int));

    cudaEvent_t tStart, tEnd, kStart, kEnd;
    CK(cudaEventCreate(&tStart)); CK(cudaEventCreate(&tEnd));
    CK(cudaEventCreate(&kStart)); CK(cudaEventCreate(&kEnd));

    CK(cudaEventRecord(tStart));
    CK(cudaMemset(d_label, 0xFF, (size_t)n * sizeof(int)));
    CK(cudaMemcpy(d_cx, res.cx.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_cy, res.cy.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

    vector<double> hsx(K), hsy(K);
    int changed = 0;

    while (res.iters < MAXIT) {
        res.iters++;
        CK(cudaMemset(d_changed, 0, sizeof(int)));
        CK(cudaMemset(d_sse, 0, sizeof(double)));
        CK(cudaMemset(d_sx, 0, (size_t)K * sizeof(double)));
        CK(cudaMemset(d_sy, 0, (size_t)K * sizeof(double)));
        CK(cudaMemset(d_cnt, 0, (size_t)K * sizeof(int)));

        CK(cudaEventRecord(kStart));
        if (useShared) {
            assign_shared_kernel<<<B, TPB, assignSmem>>>(
                d_x, d_y, n, d_cx, d_cy, K, d_label, d_changed, d_sse);
            accumulate_shared_kernel<<<B, TPB, accSmem>>>(
                d_x, d_y, n, d_label, K, d_sx, d_sy, d_cnt);
        } else {
            assign_naive_kernel<<<B, TPB>>>(
                d_x, d_y, n, d_cx, d_cy, K, d_label, d_changed, d_sse);
            accumulate_naive_kernel<<<B, TPB>>>(
                d_x, d_y, n, d_label, d_sx, d_sy, d_cnt);
        }
        CK(cudaGetLastError());
        CK(cudaEventRecord(kEnd));
        CK(cudaEventSynchronize(kEnd));

        float iterKms = 0.0f;
        CK(cudaEventElapsedTime(&iterKms, kStart, kEnd));
        res.kernelMs += iterKms;

        CK(cudaMemcpy(&changed, d_changed, sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&res.sse, d_sse, sizeof(double), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hsx.data(), d_sx, (size_t)K * sizeof(double), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hsy.data(), d_sy, (size_t)K * sizeof(double), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(res.cnt.data(), d_cnt, (size_t)K * sizeof(int), cudaMemcpyDeviceToHost));

        for (int k = 0; k < K; k++) {
            if (res.cnt[k] > 0) {
                res.cx[k] = (float)(hsx[k] / res.cnt[k]);
                res.cy[k] = (float)(hsy[k] / res.cnt[k]);
            }
        }
        CK(cudaMemcpy(d_cx, res.cx.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cy, res.cy.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

        if (verbose) {
            printf("iterasi %2d | titik berpindah = %9d | SSE (norm) = %.4f\n",
                   res.iters, changed, res.sse);
        }
        if ((long long)changed * STOP_DIV <= n) break;
    }

    CK(cudaEventRecord(tEnd));
    CK(cudaEventSynchronize(tEnd));
    CK(cudaEventElapsedTime(&res.totalMs, tStart, tEnd));

    if (fetchLabels) {
        res.labels.resize(n);
        CK(cudaMemcpy(res.labels.data(), d_label, (size_t)n * sizeof(int), cudaMemcpyDeviceToHost));
    }

    CK(cudaEventDestroy(tStart)); CK(cudaEventDestroy(tEnd));
    CK(cudaEventDestroy(kStart)); CK(cudaEventDestroy(kEnd));
    return res;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("Pemakaian: %s data_rfm.csv K [hasil_kluster.csv]\n", argv[0]);
        return 1;
    }
    int K = atoi(argv[2]);
    const char* outPath = (argc >= 4) ? argv[3] : nullptr;

    ifstream f(argv[1]);
    if (!f) { fprintf(stderr, "Tidak bisa membuka %s\n", argv[1]); return 1; }
    string line; getline(f, line);

    vector<long long> ids; vector<string> regs;
    vector<float> rawX, rawY;
    long skipped = 0; long long id; string reg; float a, b;

    while (getline(f, line)) {
        if (parseRow(line, id, reg, a, b)) {
            ids.push_back(id); regs.push_back(reg);
            rawX.push_back(a); rawY.push_back(b);
        } else skipped++;
    }

    int n = (int)rawX.size();
    if (K < 1 || K > n) { fprintf(stderr, "K harus antara 1 dan %d\n", n); return 1; }
    printf("Data terbaca: %d baris (dilewati: %ld), K = %d\n", n, skipped, K);

    double sumX = 0.0, sumY = 0.0;
    for (int i = 0; i < n; i++) { sumX += rawX[i]; sumY += rawY[i]; }
    double meanX = sumX / n, meanY = sumY / n;
    double varX = 0.0, varY = 0.0;
    for (int i = 0; i < n; i++) {
        double dx = rawX[i] - meanX, dy = rawY[i] - meanY;
        varX += dx * dx; varY += dy * dy;
    }
    double stdX = sqrt(varX / n), stdY = sqrt(varY / n);
    if (stdX < 1e-12) stdX = 1.0;
    if (stdY < 1e-12) stdY = 1.0;

    vector<float> nx(n), ny(n);
    for (int i = 0; i < n; i++) {
        nx[i] = (float)((rawX[i] - meanX) / stdX);
        ny[i] = (float)((rawY[i] - meanY) / stdY);
    }

    vector<float> cx0(K), cy0(K);
    for (int k = 0; k < K; k++) {
        long long idx = (long long)k * n / K;
        cx0[k] = nx[idx]; cy0[k] = ny[idx];
    }

    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    size_t needAssign = (size_t)TPB * sizeof(double) + (size_t)(2 * K) * sizeof(float) + (size_t)TPB * sizeof(int);
    size_t needAcc    = (size_t)K * (2 * sizeof(double) + sizeof(int));
    if (needAssign > prop.sharedMemPerBlock || needAcc > prop.sharedMemPerBlock) {
        fprintf(stderr, "Shared memory tidak cukup untuk K=%d\n", K);
        return 1;
    }
    printf("GPU aktif: %s (CC %d.%d, SM=%d)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    float *d_x, *d_y, *d_cx, *d_cy;
    int *d_label, *d_changed, *d_cnt;
    double *d_sx, *d_sy, *d_sse;
    CK(cudaMalloc(&d_x, (size_t)n * sizeof(float)));
    CK(cudaMalloc(&d_y, (size_t)n * sizeof(float)));
    CK(cudaMalloc(&d_label, (size_t)n * sizeof(int)));
    CK(cudaMalloc(&d_cx, (size_t)K * sizeof(float)));
    CK(cudaMalloc(&d_cy, (size_t)K * sizeof(float)));
    CK(cudaMalloc(&d_sx, (size_t)K * sizeof(double)));
    CK(cudaMalloc(&d_sy, (size_t)K * sizeof(double)));
    CK(cudaMalloc(&d_cnt, (size_t)K * sizeof(int)));
    CK(cudaMalloc(&d_changed, sizeof(int)));
    CK(cudaMalloc(&d_sse, sizeof(double)));

    cudaEvent_t h2dStart, h2dEnd;
    CK(cudaEventCreate(&h2dStart)); CK(cudaEventCreate(&h2dEnd));
    CK(cudaEventRecord(h2dStart));
    CK(cudaMemcpy(d_x, nx.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_y, ny.data(), (size_t)n * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaEventRecord(h2dEnd));
    CK(cudaEventSynchronize(h2dEnd));
    float h2dMs = 0.0f;
    CK(cudaEventElapsedTime(&h2dMs, h2dStart, h2dEnd));

    printf("=== [1/3] GPU NAIVE (Global atomicAdd) ===\n");
    GpuResult resNaive = runGpuMode(false, false, n, K, cx0, cy0,
                                    d_x, d_y, d_label, d_cx, d_cy,
                                    d_sx, d_sy, d_cnt, d_changed, d_sse, false);
    printf("Selesai: %d iterasi | Kernel=%.2f ms | Total(+H2D)=%.2f ms | SSE=%.4f\n\n",
           resNaive.iters, resNaive.kernelMs, resNaive.totalMs + h2dMs, resNaive.sse);

    printf("=== [2/3] GPU OPTIMASI (Shared Memory Reduction + Block Accumulation) ===\n");
    GpuResult resOpt = runGpuMode(true, true, n, K, cx0, cy0,
                                  d_x, d_y, d_label, d_cx, d_cy,
                                  d_sx, d_sy, d_cnt, d_changed, d_sse, true);
    printf("Selesai: %d iterasi | Kernel=%.2f ms | Total(+H2D)=%.2f ms | SSE=%.4f\n\n",
           resOpt.iters, resOpt.kernelMs, resOpt.totalMs + h2dMs, resOpt.sse);

    printf("=== [3/3] CPU SEKUENSIAL (Pembanding) ===\n");
    int cpuIters = 0;
    auto c0 = chrono::steady_clock::now();
    double cpuSse = kmeansCPU(nx, ny, K, cx0, cy0, cpuIters);
    double cpuMs = chrono::duration<double, milli>(chrono::steady_clock::now() - c0).count();
    printf("Selesai: %d iterasi | Waktu=%.2f ms | SSE=%.4f\n\n", cpuIters, cpuMs, cpuSse);

    double relDiff = fabs(resOpt.sse - cpuSse) / (cpuSse > 0 ? cpuSse : 1.0);
    printf("================ RINGKASAN BENCHMARK ================\n");
    printf("Transfer H2D data awal        : %.2f ms\n", h2dMs);
    printf("CPU Sekuensial                : %.2f ms (%d iterasi)\n", cpuMs, cpuIters);
    printf("GPU Naive (kernel / total)    : %.2f ms / %.2f ms\n", resNaive.kernelMs, resNaive.totalMs + h2dMs);
    printf("GPU SharedMem (kernel / total): %.2f ms / %.2f ms\n", resOpt.kernelMs, resOpt.totalMs + h2dMs);
    printf("Speedup Naive vs CPU (total)  : %.2fx\n", cpuMs / (resNaive.totalMs + h2dMs));
    printf("Speedup SharedMem vs CPU (tot): %.2fx\n", cpuMs / (resOpt.totalMs + h2dMs));
    printf("Speedup SharedMem vs Naive(k) : %.2fx\n", resNaive.kernelMs / resOpt.kernelMs);
    printf("Selisih relatif SSE GPU vs CPU: %.6f%%\n\n", relDiff * 100.0);

    printf("Centroid Akhir (Satuan Asli: Frekuensi/thn, Belanja Juta Rp/thn):\n");
    for (int k = 0; k < K; k++) {
        double realFreq  = resOpt.cx[k] * stdX + meanX;
        double realSpend = resOpt.cy[k] * stdY + meanY;
        printf("  Kluster %d: frekuensi=%.2f trx/thn, belanja=Rp %.2f jt/thn (%d pelanggan)\n",
               k, realFreq, realSpend, resOpt.cnt[k]);
    }

    if (outPath) {
        FILE* o = fopen(outPath, "w");
        if (!o) { fprintf(stderr, "Gagal menulis %s\n", outPath); return 1; }
        fprintf(o, "customer_id,region_code,frekuensi,total_belanja_juta,cluster_id\n");
        for (int i = 0; i < n; i++) {
            fprintf(o, "%lld,%s,%.2f,%.4f,%d\n",
                    ids[i], regs[i].c_str(), rawX[i], rawY[i], resOpt.labels[i]);
        }
        fclose(o);
        printf("\nHasil klusterisasi disimpan di %s\n", outPath);
    }

    CK(cudaEventDestroy(h2dStart)); CK(cudaEventDestroy(h2dEnd));
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_label);
    cudaFree(d_cx); cudaFree(d_cy); cudaFree(d_sx); cudaFree(d_sy);
    cudaFree(d_cnt); cudaFree(d_changed); cudaFree(d_sse);
    return 0;
}
