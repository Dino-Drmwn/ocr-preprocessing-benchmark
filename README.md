# OCR Preprocessing Benchmark

Evaluasi komparatif berdesain faktorial atas teknik *image preprocessing* klasik terhadap performa **Tesseract 5 (LSTM)** dan **PaddleOCR (PP-OCRv5)** pada citra dokumen terdegradasi.

- **Mata Kuliah**: Metodologi Penelitian (25TI3102) — D4 Teknik Informatika, JTK POLBAN
- **Tim Peneliti**: Muhamad Dino Dermawan (241524015) & Roufiel Hadi (241524028)
- **Repositori**: `https://github.com/Dino-Drmwn/ocr-preprocessing-benchmark`

## Struktur Repositori

```text
ocr-preprocessing-benchmark/
├── config.yaml                         # Parameter degradasi, preprocessing, OCR, & seed terkunci
├── requirements.txt                    # Daftar dependensi Python
├── LICENSE                             # Lisensi MIT untuk kode proyek
├── .gitignore                          # Mengecualikan citra turunan & cache lokal
├── README.md                           # Dokumentasi utama & panduan reproduksi
├── docs/
│   └── ETHICS_AND_DATA_MANAGEMENT.md   # Protokol bebas PII, etika, & kepatuhan lisensi
├── src/
│   ├── render_pages.py                 # Rendering halaman A5 300 DPI + ground truth eksak + filter PII
│   ├── degrade.py                      # Sintesis degradasi terkontrol (seed 42 + page_id) + SHA-256
│   ├── preprocess.py                   # 7 perlakuan OpenCV (P0–P6) tanpa akses ground truth
│   └── evaluate.py                     # Normalisasi Unicode NFC, CER/WER, & timer perf_counter
├── data/                               # Direktori data (citra turunan di-ignore dari Git)
└── results/                            # Direktori keluaran log & tabel evaluasi
```

## Lingkungan Eksekusi & Instalasi

1. Pastikan **Python 3.11** dan binary **Tesseract 5** sudah terpasang di sistem.
2. Buat virtual environment dan pasang dependensi:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Catat lingkungan perangkat keras sebelum menjalankan eksperimen:
   ```bash
   pip freeze > results/pip_freeze.txt
   ```

## Determinisme & Reproducibility

- **Global Random Seed**: `42` (`PYTHONHASHSEED=42`, Python `random`, dan `numpy.random.default_rng(42)`).
- **Seed Degradasi per Halaman**: `42 + page_id` sehingga pola *noise* unik per halaman namun identik (*bit-for-bit reproducible*) saat dijalankan ulang.
- **Kontrol Thread**: `OMP_THREAD_LIMIT=1` untuk Tesseract dan jumlah *thread* tetap untuk PaddleOCR.
- **Pencegahan Data Leakage**: Seluruh parameter pada `config.yaml` dikalibrasi **hanya** menggunakan 10 halaman *pilot set* lalu dikunci melalui `git tag pilot-frozen` sebelum 100 halaman *evaluation set* diproses.

## Etika Penelitian, Privasi (Bebas PII), & Lisensi

- **Bebas PII**: Seluruh citra disintesis dari korpus teks cetak berbahasa Inggris domain publik (Project Gutenberg), tanpa subjek manusia maupun dokumen pribadi. Skrip `src/render_pages.py` menyaring teks dengan *regex* terhadap alamat email, nomor telepon, dan nomor identitas sebelum rendering.
- **Inferensi Lokal (Offline)**: Tesseract 5 dan PaddleOCR dijalankan secara lokal tanpa mengirim data ke layanan *cloud* pihak ketiga.
- **Lisensi**:
  - Kode proyek: **MIT License**
  - Teks sumber: **Public Domain (Project Gutenberg)**
  - OpenCV, Tesseract 5, PaddleOCR, `jiwer`: **Apache-2.0**
  - `rapidfuzz`: **MIT**
  - Font Liberation (Serif & Sans): **SIL OFL 1.1**
