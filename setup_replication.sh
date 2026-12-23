#!/usr/bin/env bash
set -e

echo "Menunggu ketiga node PostgreSQL siap..."
for c in pg_shard_barat pg_shard_tengah pg_shard_timur; do
  until docker exec "$c" pg_isready -U admin -d ecommerce_db >/dev/null 2>&1; do
    sleep 1
  done
done

echo "1. Membuat PUBLICATION di pg_shard_barat..."
docker exec -i pg_shard_barat psql -v ON_ERROR_STOP=1 -U admin -d ecommerce_db -c \
  "CREATE PUBLICATION pub_master FOR TABLE master_region;"

echo "2. Membuat SUBSCRIPTION di pg_shard_tengah..."
docker exec -i pg_shard_tengah psql -v ON_ERROR_STOP=1 -U admin -d ecommerce_db -c \
  "CREATE SUBSCRIPTION sub_master_tengah
   CONNECTION 'host=pg_shard_barat port=5432 dbname=ecommerce_db user=admin password=password123'
   PUBLICATION pub_master;"

echo "3. Membuat SUBSCRIPTION di pg_shard_timur..."
docker exec -i pg_shard_timur psql -v ON_ERROR_STOP=1 -U admin -d ecommerce_db -c \
  "CREATE SUBSCRIPTION sub_master_timur
   CONNECTION 'host=pg_shard_barat port=5432 dbname=ecommerce_db user=admin password=password123'
   PUBLICATION pub_master;"

sleep 3
echo "=== Verifikasi hasil replikasi di ketiga node ==="
for c in pg_shard_barat pg_shard_tengah pg_shard_timur; do
  echo "--- $c ---"
  docker exec -i "$c" psql -U admin -d ecommerce_db -c "SELECT * FROM master_region ORDER BY region_code;"
done
