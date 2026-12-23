#!/usr/bin/env bash
set -e

echo "=== [A] Reset & Load CSV Fragmentasi ke 3 Shard PostgreSQL ==="
for pair in "pg_shard_barat:barat.csv" "pg_shard_tengah:tengah.csv" "pg_shard_timur:timur.csv"; do
  shard="${pair%%:*}"
  file="${pair##*:}"
  {
    echo "TRUNCATE TABLE pelanggan_rfm;"
    echo "\copy pelanggan_rfm(customer_id,region_code,frekuensi,total_belanja_juta) FROM STDIN WITH (FORMAT csv)"
    cat "$file"
    echo '\.'
  } | docker exec -i "$shard" psql -v ON_ERROR_STOP=1 -U admin -d ecommerce_db
done

echo "=== [B] Scatter-Gather Export (JOIN Fragmentasi + Replikasi -> CSV) ==="
echo "customer_id,region_code,frekuensi,total_belanja_juta" > data_rfm.csv
for shard in pg_shard_barat pg_shard_tengah pg_shard_timur; do
  docker exec -i "$shard" psql -v ON_ERROR_STOP=1 -U admin -d ecommerce_db -c \
    "\copy (SELECT p.customer_id, p.region_code, p.frekuensi, p.total_belanja_juta FROM pelanggan_rfm p JOIN master_region r ON p.region_code = r.region_code WHERE r.aktif = TRUE) TO STDOUT WITH (FORMAT csv)" \
    >> data_rfm.csv
done
echo "Total baris data_rfm.csv (termasuk header): $(wc -l < data_rfm.csv)"

echo "=== [C] Eksekusi K-Means CUDA (GPU Naive vs GPU SharedMem vs CPU) ==="
./kmeans_cuda data_rfm.csv 5 hasil_kluster.csv

echo "=== [D] Round-Trip Update cluster_id ke Masing-Masing Shard ==="
awk -F',' 'NR>1 && $2=="BARAT"  {print $1","$5}' hasil_kluster.csv > res_barat.csv
awk -F',' 'NR>1 && $2=="TENGAH" {print $1","$5}' hasil_kluster.csv > res_tengah.csv
awk -F',' 'NR>1 && $2=="TIMUR"  {print $1","$5}' hasil_kluster.csv > res_timur.csv

for pair in "pg_shard_barat:res_barat.csv" "pg_shard_tengah:res_tengah.csv" "pg_shard_timur:res_timur.csv"; do
  shard="${pair%%:*}"
  file="${pair##*:}"
  echo "--- Ringkasan kluster tersimpan di $shard ---"
  {
    echo "CREATE TEMP TABLE tmp_k (customer_id BIGINT, cluster_id INT);"
    echo "\copy tmp_k FROM STDIN WITH (FORMAT csv)"
    cat "$file"
    echo '\.'
    echo "UPDATE pelanggan_rfm p SET cluster_id = t.cluster_id FROM tmp_k t WHERE p.customer_id = t.customer_id;"
    echo "SELECT cluster_id, COUNT(*) AS jml, ROUND(AVG(frekuensi)::numeric,2) AS avg_frek, ROUND(AVG(total_belanja_juta)::numeric,2) AS avg_belanja_jt FROM pelanggan_rfm GROUP BY cluster_id ORDER BY cluster_id;"
  } | docker exec -i "$shard" psql -v ON_ERROR_STOP=1 -U admin -d ecommerce_db
done
