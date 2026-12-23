CREATE TABLE master_region (
    region_code VARCHAR(10) PRIMARY KEY,
    nama_wilayah VARCHAR(60) NOT NULL,
    aktif BOOLEAN NOT NULL DEFAULT TRUE,
    keterangan VARCHAR(100)
);

INSERT INTO master_region (region_code, nama_wilayah, aktif, keterangan) VALUES
('BARAT',  'Jabodetabek, Jabar, Banten, Sumatra', TRUE, 'Shard utama Barat'),
('TENGAH', 'Jateng, DIY, Kalimantan',             TRUE, 'Shard Tengah'),
('TIMUR',  'Jatim, Bali, Sulawesi, Ind. Timur',   TRUE, 'Shard Timur');

CREATE TABLE pelanggan_rfm (
    customer_id BIGINT PRIMARY KEY,
    region_code VARCHAR(10) NOT NULL CHECK (region_code = 'BARAT'),
    frekuensi DOUBLE PRECISION NOT NULL,
    total_belanja_juta DOUBLE PRECISION NOT NULL,
    cluster_id INT DEFAULT NULL
);
