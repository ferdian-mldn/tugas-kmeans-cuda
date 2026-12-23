# Segmentasi Pelanggan E-Commerce Nasional Berbasis RFM dengan Distributed PostgreSQL dan K-Means Clustering (CUDA)

Implementasi komputasi paralel dan sistem basis data terdistribusi untuk mengelompokkan **1.200.000 data pelanggan e-commerce** ke dalam **K = 5 segmen** berdasarkan dua fitur perilaku belanja (`frekuensi` transaksi/tahun dan `total_belanja_juta` dalam juta Rupiah/tahun) dengan normalisasi **Z-score**.

- **Nama:** Ferdian Maulidin
- **Program Studi:** Teknik Informatika, Fakultas Sains dan Teknologi — Universitas Muhammadiyah Sukabumi (UMMI)
- **Mata Kuliah:** Komputasi Paralel dan Terdistribusi

---

## Video Demonstrasi (YouTube)

- **Tautan Video:** *(isi setelah upload ke YouTube — contoh: `https://youtu.be/xxxxxxxxxxx`)*
- **Ringkasan Isi Video:**
  1. Penjelasan studi kasus & normalisasi Z-score
  2. Arsitektur 3 shard PostgreSQL (fragmentasi horizontal + logical replication)
  3. Verifikasi lingkungan GPU (`nvidia-smi`, `nvcc`, `./devquery`)
  4. Demo live fragmentasi & replikasi (`UPDATE` node Barat -> `SELECT` node Timur)
  5. Penjelasan kernel CUDA Naive vs optimasi Shared Memory
  6. Eksekusi pipeline end-to-end (`./run_pipeline.sh`) & analisis hasil benchmark

---

## Arsitektur Sistem Terdistribusi

Proyek ini menjalankan **3 node PostgreSQL 16** menggunakan Docker Compose yang menggabungkan **fragmentasi horizontal** dan **logical replication** (`wal_level=logical`):

| Container | Port Host | Fragmentasi Horizontal (`pelanggan_rfm`) | Baris Data Aktual | Replikasi (`master_region`) |
| :--- | :--- | :--- | :---: | :--- |
| `pg_shard_barat` | `5433` | `CHECK (region_code = 'BARAT')` (~50%) | 600.498 | **Publisher** (`pub_master`) |
| `pg_shard_tengah` | `5434` | `CHECK (region_code = 'TENGAH')` (~25%) | 299.757 | **Subscriber #1** (`sub_master_tengah`) |
| `pg_shard_timur` | `5435` | `CHECK (region_code = 'TIMUR')` (~25%) | 299.745 | **Subscriber #2** (`sub_master_timur`) |

Total data pada ketiga shard: **1.200.000 pelanggan** (0 nilai null).

### Alur Data End-to-End
1. **Load Fragmentasi:** Data sintetis RFM (`gen_rfm.cpp`, seed `42`) dipecah ke 3 shard sesuai `region_code`.
2. **Replikasi Referensi:** Tabel `master_region` diperbarui di `pg_shard_barat` dan direplikasi otomatis ke node Tengah & Timur.
3. **Scatter-Gather Export (SQL -> CSV):** Query `JOIN pelanggan_rfm` dengan `master_region` (`WHERE r.aktif = TRUE`) dari ketiga shard digabung ke `data_rfm.csv`.
4. **Komputasi GPU (CUDA):** Program `kmeans_cuda` membandingkan 3 mode pada data dan centroid awal yang identik: **GPU Naive** (`atomicAdd` global), **GPU Optimasi** (*shared memory* + reduksi pohon biner & akumulasi per block), serta **CPU Sekuensial**, lalu menyimpan `hasil_kluster.csv`.
5. **Round-Trip Update (CSV -> Shards):** Label `cluster_id` didistribusikan kembali ke masing-masing shard PostgreSQL sesuai `region_code`.

---

## Spesifikasi Lingkungan Uji

| Komponen | Spesifikasi |
| :--- | :--- |
| OS / Environment | Ubuntu 22.04.5 LTS (WSL2) |
| GPU | NVIDIA GeForce RTX 2050 (1 GPU) |
| Compute Capability | 8.6 |
| Jumlah SM / Max Threads per SM | 16 SM / 1536 threads |
| Global Memory (VRAM) | 4.00 GB (4096 MiB) |
| Shared Memory per Block | 48 KB |
| Max Threads per Block / Ukuran Warp | 1024 / 32 |
| Maks Thread Aktif Total | 24.576 thread |
| Driver / CUDA Toolkit (`nvcc`) | Driver KMD 617.14 (CUDA UMD 13.4) / CUDA 13.3 (V13.3.73) |
| Docker / Docker Compose | Docker 29.1.3 / Docker Compose v2.40.3 |

---

## Struktur File

```text
tugas_kmeans_cuda/
├── docker-compose.yml       # Definisi 3 container PostgreSQL 16
├── sql/
│   ├── init_barat.sql       # Skema + seed master_region (Publisher)
│   ├── init_tengah.sql      # Skema shard Tengah (Subscriber)
│   └── init_timur.sql       # Skema shard Timur (Subscriber)
├── setup_replication.sh     # Pembuatan publication & subscription replikasi logis
├── devquery.cu              # Pengecekan properti GPU CUDA
├── gen_rfm.cpp              # Pembangkit dataset RFM sintetis 3 wilayah (seed 42)
├── kmeans_cuda.cu           # K-Means CUDA (Naive, Shared Memory) + baseline CPU
├── run_pipeline.sh          # Otomasi load -> export -> CUDA -> round-trip update
├── plot_kluster.py          # Pembuatan scatter plot visualisasi 5 kluster
├── visualisasi_kluster.png  # Output grafik hasil klusterisasi
├── .gitignore               # Mengecualikan *.csv, *.nsys-rep, *.sqlite, dan biner
└── README.md
```

---

## Cara Menjalankan

### 1. Verifikasi GPU & Compile `devquery`
```bash
nvidia-smi
nvcc --version
nvcc devquery.cu -o devquery && ./devquery
```

### 2. Nyalakan 3 Shard PostgreSQL & Aktifkan Logical Replication
```bash
chmod +x setup_replication.sh run_pipeline.sh
docker compose up -d
./setup_replication.sh
```

*(Opsional — uji live replikasi)*:
```bash
docker exec -i pg_shard_barat psql -U admin -d ecommerce_db -c \
  "UPDATE master_region SET keterangan='Updated Live dari Barat' WHERE region_code='TIMUR';"
docker exec -i pg_shard_timur psql -U admin -d ecommerce_db -c \
  "SELECT * FROM master_region WHERE region_code='TIMUR';"
```

### 3. Generate Dataset & Compile Program CUDA
```bash
g++ -O2 gen_rfm.cpp -o gen_rfm
./gen_rfm 1200000

# Jika -arch=native tidak didukung pada versi CUDA tertentu, gunakan -arch=sm_86
nvcc -O3 -arch=native kmeans_cuda.cu -o kmeans_cuda
```

### 4. Jalankan Pipeline End-to-End
```bash
./run_pipeline.sh
```

### 5. Verifikasi Memori, Profiling & Visualisasi
```bash
# Cek error akses memori GPU (pada WSL2/WDDM tertentu memerlukan EnableDebuggerInterface.bat)
compute-sanitizer ./kmeans_cuda data_rfm.csv 5

# Profiling linimasa kernel dan transfer memori
nsys profile --stats=true -o profil_kmeans ./kmeans_cuda data_rfm.csv 5
nsys stats --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum profil_kmeans.sqlite

# Buat grafik scatter plot kluster (sampel 15.000 titik)
python3 plot_kluster.py
```

### 6. Bersihkan Container Setelah Selesai
```bash
docker compose down
```

---

## Hasil Benchmark & Verifikasi

Pengukuran diambil dari eksekusi mandiri `./kmeans_cuda data_rfm.csv 5 hasil_kluster.csv` (`n = 1.200.000`, `K = 5`, berhenti pada iterasi ke-22 saat titik berpindah `113 <= 120` atau `0,01%`):

| Mode | Ukuran Data (`n`) | Iterasi | Waktu Kernel (ms) | Waktu Total + H2D (ms) | Speedup Kernel vs CPU | Speedup Total vs CPU | SSE (Normalized) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CPU Sekuensial | 1.200.000 | 22 | — | 143.69 | 1.00x | 1.00x | 156184.5238 |
| GPU Naive (`atomicAdd` global) | 1.200.000 | 22 | 103.91 | 114.54 | 1.38x | 1.25x | 156184.5239 |
| GPU Shared Memory | 1.200.000 | 22 | 45.14 | 56.28 | 3.18x | 2.55x | 156184.5239 |

- **Transfer H2D data awal:** `2.00 ms`
- **Speedup Shared Memory vs Naive (kernel):** `2.30x`
- **Selisih relatif SSE GPU vs CPU:** `0.000000%` (selisih absolut `0.0001`)

### Rincian Profiling Nsight Systems (`profil_kmeans.sqlite`, 22 iterasi/mode)

| Kernel / Operasi | Jumlah Eksekusi | Total Waktu (ms) | Rata-rata (ms) |
| :--- | :---: | :---: | :---: |
| `assign_naive_kernel` | 22 | 54.58 | 2.48 |
| `accumulate_naive_kernel` | 22 | 48.34 | 2.20 |
| `assign_shared_kernel` | 22 | 3.32 | 0.15 |
| `accumulate_shared_kernel` | 22 | 39.26 | 1.78 |
| `cudaMemcpy` Host-to-Device | 94 | 1.75 | 0.02 |
| `cudaMemcpy` Device-to-Host | 221 | 1.74 | 0.01 |

*(Total waktu kernel Naive pada trace: `102.91 ms`; Shared Memory: `42.58 ms` — percepatan `2.42x`, dengan peningkatan terbesar `16.45x` pada fase `assign`.)*

### Catatan `compute-sanitizer` (WSL2 / WDDM)
Saat dijalankan di lingkungan WSL2 pada perangkat uji, `compute-sanitizer` menampilkan 2 error konfigurasi antarmuka (`Failed to initialize WDDM debugger interface` dan `Device not supported`), bukan error akses memori pada kernel CUDA. Program `kmeans_cuda` tetap selesai berjalan normal dengan hasil SSE identik (`156184.5239`).

---

## Centroid Akhir (Satuan Asli)

| Kluster | Frekuensi (trx/tahun) | Total Belanja (Juta Rp/tahun) | Jumlah Pelanggan | Proporsi | Interpretasi Segmen |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | 4.25 | Rp 1.30 jt | 479.143 | 39.93% | **Low Value** (gabungan segmen *Dormant* & *Casual*) |
| 1 | 15.09 | Rp 5.98 jt | 246.421 | 20.54% | **Loyal Regular** (belanja menengah, rutin) |
| 2 | 22.04 | Rp 18.54 jt | 117.181 | 9.77% | **Ultra VIP / Top Spender** (segmen VIP atas) |
| 3 | 21.99 | Rp 14.59 jt | 121.481 | 10.12% | **VIP / High Value** (segmen VIP bawah) |
| 4 | 26.16 | Rp 4.51 jt | 235.774 | 19.65% | **High-Frequency / Promo Hunter** (sering belanja, nominal rendah) |

### Visualisasi Kluster

![Visualisasi Kluster K-Means CUDA](visualisasi_kluster.png)

---

## Analisis Singkat

- **Bottleneck `atomicAdd` global vs Shared Memory:** Pada fase *assign*, pemindahan centroid ke *shared memory* dan reduksi pohon biner per block memangkas waktu kernel dari `54.58 ms` menjadi `3.32 ms` (`16.45x` lebih cepat). Pada fase *accumulate*, pengurangan waktu lebih moderat (`48.34 ms` -> `39.26 ms`, `1.23x`) karena `atomicAdd` tipe `double` di *shared memory* masih bersaing di `K = 5` alamat yang sama dalam tiap block (256 thread).
- **Akurasi numerik:** Perbedaan absolut SSE antara GPU (`156184.5239`) dan CPU (`156184.5238`) hanya `0.0001` (`0.000000%` relatif), wajar akibat urutan penjumlahan *floating-point* paralel yang tidak asosiatif.
- **Sensitivitas centroid awal (*local optimum*):** Metode pemilihan centroid awal `idx = k * n / K` menempatkan dua titik awal di area belanja tinggi sehingga kelompok VIP terbelah menjadi Kluster 2 dan 3, sementara dua kelompok belanja kecil di kiri bawah menyatu ke Kluster 0. Ini menunjukkan sifat klasik K-Means yang sensitif terhadap inisialisasi awal.
- **Overhead Host-to-Device & sinkronisasi:** Waktu total GPU (`56.28 ms`) lebih tinggi sekitar `11.14 ms` dari waktu kernel saja (`45.14 ms`) akibat transfer data awal H2D, `cudaMemset`, penyalinan ulang centroid/SSE per iterasi, dan sinkronisasi PCIe—membatasi speedup total di `2.55x` dibanding speedup kernel `3.18x`.
