# Protokol Eksperimen

Lihat berkas ini sebelum menjalankan benchmark. Konfigurasi dan analysis plan harus dibekukan setelah pilot dan sebelum test. Detail asumsi, unit analisis, koreksi uji, serta batas interpretasi tercatat di [ETHICS_AND_DATA_MANAGEMENT.md](ETHICS_AND_DATA_MANAGEMENT.md) dan [README.md](../README.md).

## Urutan

1. Unduh/siapkan teks sumber dan render manifest.
2. Buat degradasi terkontrol.
3. Jalankan pilot saja. Periksa output OCR, batas halaman, kestabilan dan waktu.
4. Bekukan commit konfigurasi dan analysis plan.
5. Jalankan test sekali sesuai commit tersebut.
6. Simpan hasil mentah dan jalankan `analyze_results.py`.

## Pencatatan

Gunakan `config.yaml` sebagai parameter mesin. Catat versi environment, model, font, sistem operasi, prosesor, status run, retry dan hash manifest bersama hasil. Jika ada perubahan yang memengaruhi hasil, tandai sebagai versi protokol baru.
