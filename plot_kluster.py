import csv, random, matplotlib.pyplot as plt

with open("hasil_kluster.csv") as f:
    rows = list(csv.DictReader(f))
sample = random.sample(rows, min(15000, len(rows)))

x = [float(r["frekuensi"]) for r in sample]
y = [float(r["total_belanja_juta"]) for r in sample]
c = [int(r["cluster_id"]) for r in sample]

plt.figure(figsize=(8, 5))
sc = plt.scatter(x, y, c=c, s=4, alpha=0.6, cmap="tab10")
plt.xlabel("Frekuensi Transaksi / Tahun")
plt.ylabel("Total Belanja (Juta Rp) / Tahun")
plt.title("Segmentasi Pelanggan E-Commerce (K-Means CUDA, K=5)")
plt.legend(*sc.legend_elements(), title="Kluster")
plt.tight_layout()
plt.savefig("visualisasi_kluster.png", dpi=150)
print("Tersimpan: visualisasi_kluster.png")
