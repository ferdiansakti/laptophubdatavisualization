# LaptopHub - Streamlit Data Intelligence Dashboard

Dashboard analitik LaptopHub yang membaca dataset secara otomatis dari repository GitHub melalui folder `dataset/`.

## Struktur repository

```text
laptophub-data-intelligence/
├── app.py
├── requirements.txt
├── README.md
└── dataset/
    ├── inventory.csv
    └── transactions.csv
```

Letakkan file `inventory.csv` dan `transactions.csv` di dalam folder `dataset/`. Nama file harus persis sama. Folder `dataset/` dan kedua file CSV harus ikut di-commit dan di-push ke GitHub agar Streamlit Community Cloud dapat membacanya.

## Fitur dashboard

1. **Executive Overview** - KPI inventaris, distribusi stok merek dan kondisi, serta distribusi harga.
2. **Data Understanding** - preview data mentah, tipe data, missing values, dan nilai unik.
3. **Data Quality** - cleaning, normalisasi SKU, validasi merek-model, dan audit integrasi transaksi.
4. **Business Insights** - enam pertanyaan bisnis dari notebook LaptopHub.
5. **Machine Learning** - training dan evaluasi Linear Regression serta Random Forest, visualisasi aktual vs prediksi, dan form estimasi harga.
6. **Recommendations** - temuan dan rekomendasi dengan batas interpretasi.
7. **Data & Export** - unduh data hasil cleaning, audit, dan ringkasan analisis.

## Menjalankan secara lokal

Disarankan menggunakan Python 3.10 atau lebih baru.

```bash
python -m venv .venv
```

Windows:
```bash
.venv\\Scripts\\activate
```

Linux/macOS:
```bash
source .venv/bin/activate
```

Install dependensi dan jalankan:
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Sumber data pada aplikasi

Pilihan default adalah **Dataset Repository**. Aplikasi membaca:
- `dataset/inventory.csv`
- `dataset/transactions.csv`


Aplikasi menggunakan cache Streamlit. Metadata waktu modifikasi file menjadi bagian dari cache key, sehingga perubahan file CSV di repository akan memicu pembacaan ulang setelah aplikasi menerima versi repository terbaru.

## Skema kolom minimum

### `inventory.csv`

`sku, brand, model, processor, ram_gb, storage_gb, storage_type, gpu, screen_inches, condition, category, target_usage, price, stock, year`

Kolom tambahan yang didukung: `battery_health_pct, warranty, description`.

### `transactions.csv`

`transaction_id, sku, brand, payment_method, sales_channel, customer_city, transaction_status, salesperson, unit_cost, unit_selling_price, quantity_sold, discount_pct, transaction_date`

Header kolom tidak sensitif terhadap huruf besar/kecil; spasi di awal/akhir nama kolom akan dibersihkan.

## Deploy ke Streamlit Community Cloud

1. Push seluruh project ke GitHub, termasuk folder `dataset/` dan kedua CSV.
2. Buka https://share.streamlit.io/ dan pilih **Create app**.
3. Pilih repository, branch, dan main file path `app.py`.
4. Klik **Deploy**.

**Privasi:** repository publik membuat dataset dapat diakses publik. Jika dataset bersifat internal atau memuat informasi sensitif, gunakan repository private dan pastikan akses aplikasi dikonfigurasi sesuai kebutuhan. Jangan commit kredensial atau data pribadi.

## Catatan metodologi

- Cleaning mencakup normalisasi SKU, validasi rentang nilai, konsolidasi SKU duplikat (stok menggunakan nilai maksimum), imputasi median untuk numerik, dan `Unknown` untuk kategori kosong.
- Integrasi transaksi ke inventory menggunakan SKU. Baris transaksi yang tidak cocok tetap terlihat pada audit.
- Analisis spesifikasi terlaris hanya memakai transaksi `Completed` yang SKU-nya cocok dengan inventory.
- Eksperimen ML memakai fitur `brand, processor, ram_gb, storage_gb, storage_type, gpu, screen_inches, condition, category, target_usage, year`, target `price`, split 80:20, `random_state=42`, imputasi + scaling untuk numerik, dan imputasi + one-hot encoding untuk kategorikal.
- MAE dan RMSE dinyatakan dalam Rupiah. R² bukan persentase akurasi.
- Korelasi RAM dan harga tidak membuktikan hubungan sebab-akibat.
