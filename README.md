# OCR Preprocessing Benchmark

Program eksperimen untuk mengukur pengaruh preprocessing klasik terhadap OCR Tesseract 5 dan PaddleOCR PP-OCRv5 pada halaman teks Inggris yang disintesis dengan degradasi citra terkontrol.

**Status:** program sudah memiliki alur dataset, preprocessing, OCR, logging, dan analisis. Belum ada hasil penelitian yang dimasukkan. Jalankan pilot, kunci konfigurasi, lalu jalankan test set sebelum menulis kesimpulan empiris.

## Desain penelitian yang dikodekan

- 10 buku untuk test, masing-masing 10 halaman. Satu buku berbeda dipakai hanya untuk pilot 10 halaman. Pemisahan berdasarkan buku menjaga sumber pilot dan test tetap terpisah.
- 100 halaman test × 10 kondisi (bersih, noise 3 tingkat, blur 3 tingkat, kontras rendah 3 tingkat) × 7 perlakuan × 2 mesin OCR = 14.000 sel benchmark.
- Setiap sel OCR memiliki tiga pengulangan terukur. Program mencatat satu baris per pengulangan. Warm-up satu kali per mesin memakai citra pilot, dikeluarkan dari hasil.
- CER adalah outcome primer. WER adalah outcome sekunder. Waktu preprocessing, waktu OCR, dan waktu total dicatat terpisah.
- Pengulangan runtime diringkas ke halaman yang sama dan tidak dianggap sebagai sampel independen.
- Karena 10 halaman diambil dari setiap buku, inferensi menggunakan ringkasan per buku (n=10), bukan menganggap 100 halaman sebagai sampel independen. Sepuluh judul adalah sumber tetap yang dipilih untuk benchmark, bukan sampel acak semua buku; klaim tidak digeneralisasi ke seluruh Gutenberg. Seluruh halaman tetap masuk ringkasan deskriptif.

## Isi repositori

```text
config.yaml
src/
  render_pages.py       # unduh sumber Gutenberg, seleksi segmen, render A5, ground truth, manifest
  degrade.py            # noise, blur, kontras rendah, checksum
  preprocess.py         # P0–P6
  ocr_engine.py         # adaptor lokal Tesseract dan PaddleOCR
  run_benchmark.py      # runner faktorial, pengacakan urutan, retry, logging
  evaluate.py           # normalisasi NFC, CER/WER, pengulangan runtime
  analyze_results.py    # analisis dan keluaran ringkasan

data/books/             # cache teks Project Gutenberg
data/generated/         # citra dan manifest, tidak disimpan ke Git
results/                 # observasi mentah dan tabel analisis, tidak disimpan ke Git
```

## Kebutuhan lingkungan

- Python 3.11 x64
- Tesseract 5 dan data bahasa `eng`
- PaddleOCR 3.0.3 dan PaddlePaddle 3.0.0 CPU
- Font Times New Roman dan Arial di Windows; atau Liberation Serif dan Liberation Sans pada Linux
- Ruang disk untuk citra. Manifest mencakup 1.100 citra bersih/terdegradasi untuk 100 halaman test dan 10 pilot (10 kondisi per halaman); preprocessing diterapkan saat benchmark berjalan, bukan disimpan sebagai 7.000 salinan permanen.

Buat lingkungan Python baru, lalu pasang PaddlePaddle dengan indeks CPU resmi. Setelah itu pasang dependensi Python:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install paddlepaddle==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m pip install -r requirements.txt
python -m src.run_benchmark --help
```

Tesseract adalah aplikasi sistem. Pastikan `tesseract --version` bekerja atau isi `ocr_engines.tesseract.executable` di `config.yaml`. Model PaddleOCR akan diunduh saat inisialisasi pertama jika belum ada di cache. Eksekusi OCR tetap berjalan lokal; unduhan model berbeda dari pengiriman citra ke layanan OCR cloud.

## Urutan menjalankan eksperimen

1. Tinjau `config.yaml` dan protokol `docs/PROTOKOL_EKSPERIMEN.md`. Pastikan daftar buku, font, model, parameter dan analisis sudah disetujui kelompok.
2. Bentuk dataset. Perintah ini mengunduh teks Project Gutenberg yang tercantum dan menyimpan checksum sumber, font, serta citra:

   ```powershell
   python -m src.render_pages --split all
   python -m src.degrade --split all
   ```

   Jika teks sudah disediakan di `data/books/<ID>.txt`, gunakan `--no-download` pada renderer.
3. Jalankan pilot saja:

   ```powershell
   python -m src.run_benchmark --split pilot --engine all
   ```

   Periksa keluaran, determinisme, hasil per font dan perilaku kegagalan. Jika mengubah parameter setelah pilot, bangun ulang manifest dan catat commit baru. Jangan mengubah konfigurasi setelah melihat hasil test.
4. Bekukan `config.yaml` dan rencana analisis di Git. Baru setelah itu jalankan test:

   ```powershell
   python -m src.run_benchmark --split test --engine all --resume
   python -m src.analyze_results
   ```

   `--resume` melanjutkan sel yang telah selesai. Simpan commit, tag Git, versi paket, versi Tesseract, OS, CPU, font hash dan versi model pada laporan eksperimen.

## Berkas hasil

- `data/generated/manifest_clean.csv` mencatat `page_id`, split, buku, segmen teks, font dan hash sumber/citra.
- `data/generated/manifest_all_conditions.csv` mencatat 10 citra kondisi per halaman dan checksum.
- `data/generated/ground_truth.jsonl` menghubungkan halaman dengan teks sumber.
- `results/observations.csv` berisi keluaran OCR dan pengukuran per pengulangan.
- `results/analysis/` berisi tabel CSV per RQ, `analysis_report.md`, heatmap CER per kondisi, dan plot Pareto CER–waktu deskriptif.

Keluaran OCR disimpan mentah untuk memastikan metrik bisa dihitung ulang. Untuk data ini, kontennya berasal dari buku domain publik. Jangan masukkan sumber yang berisi data pribadi.

## Definisi analisis

**RQ1.** Untuk setiap mesin, CER dirata-ratakan pada 10 kondisi per halaman lalu dirata-ratakan per buku (10 buku menjadi unit inferensi). Uji Friedman tujuh perlakuan dikoreksi Holm pada dua uji omnibus, satu per mesin; enam perbandingan P0 terhadap P1–P6 memakai Wilcoxon berpasangan dan koreksi Holm dalam satu keluarga 12 perbandingan lintas dua mesin. WER dilaporkan sebagai outcome sekunder.

**RQ2.** Per halaman dan teknik, Degradation Gap (DG) adalah CER pada kondisi degradasi dikurangi CER bersih. DG dirata-ratakan pada tiga tingkat keparahan dan halaman di dalam setiap buku. Friedman omnibus dikoreksi Holm atas enam strata; P0 dibandingkan dengan P1–P6 menggunakan Wilcoxon berpasangan dan Holm atas 36 perbandingan. CER absolut dan hasil tiap tingkat tetap dilaporkan agar DG kecil tidak salah dibaca sebagai akurasi tinggi.

**RQ3.** Waktu total dirata-ratakan per halaman untuk semua kondisi, lalu per buku. Uji waktu memakai 10 ringkasan buku per mesin; Spearman antara perubahan CER dan waktu juga memakai 10 pasangan buku per perlakuan dan mesin. Frontier Pareto bersifat deskriptif per mesin dan kondisi.

CI bootstrap diambil dengan resampling buku berpasangan. Asumsi uji, jumlah buku lengkap, data gagal, dan semua perubahan protokol harus dicatat sebelum menginterpretasikan p-value. Ukuran inferensial hanya 10 judul yang dipilih tetap; hasilnya merangkum sumber ini, bukan semua buku Gutenberg, dengan daya terbatas. Rencana masih perlu peer review statistik dosen sebelum test set dibuka.

## Batas interpretasi

Eksperimen memakai prosa Inggris satu kolom, citra hasil rendering komputer, dua keluarga font, dan tiga degradasi sintetis. Hasil tidak mewakili dokumen hasil pemindaian nyata, bahasa Indonesia, handwriting, tata letak multi-kolom, skew, atau bayangan. Model OCR pra-latih mungkin pernah melihat sebagian teks Project Gutenberg saat pelatihan, dan hal itu tidak dapat dikesampingkan. Sebut hasil sebagai benchmark terkontrol, bukan bukti performa produksi.

## Referensi sumber sistem

- Project Gutenberg, “Free eBooks”: https://www.gutenberg.org/
- PaddleOCR 3.0.3, dokumentasi instalasi: https://www.paddleocr.ai/v3.0.3/en/quick_start.html
- PaddleOCR 3.x, API OCR dan opsi `PP-OCRv5`: https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html
