# Protokol Etika Penelitian, Privasi Data, & Reproducibility (Modul 11)

## 1. Privasi Data & Anonimisasi (Bebas PII)
- Sumber teks berasal dari korpus buku berbahasa Inggris berlisensi **Public Domain (Project Gutenberg)**.
- Tidak ada subjek manusia, dokumen pribadi, rekam medis, maupun pindaian identitas (e-KTP/SIM) yang digunakan.
- Skrip `src/render_pages.py` menerapkan filter *regex* (`contains_pii()`) untuk mengeksklusi segmen teks yang mengandung pola alamat email, nomor telepon, atau deret angka identitas/rekening sebelum dirender.
- Log eksekusi disanitasi dari *path* lokal dan nama pengguna komputer.
- Kedua mesin OCR (Tesseract 5 dan PaddleOCR PP-OCRv5) dijalankan 100% lokal (*offline*).

## 2. Reproducibility & Determinisme
- `PYTHONHASHSEED=42` dan `random seed = 42` dikunci pada seluruh skrip.
- Degradasi per halaman memakai seed turunan `42 + page_id`.
- Integritas setiap citra diverifikasi dengan *checksum* SHA-256 pada `manifest.csv`.
- Urutan kerja dikunci menggunakan penanda versi Git:
  1. `pilot-frozen`: konfigurasi `config.yaml` dikunci setelah kalibrasi 10 halaman pilot.
  2. `analysis-plan-v1`: rencana analisis (Modul 10) dibekukan sebelum eksekusi 100 halaman uji.
  3. `test-run-v1`: hasil eksekusi final dilaporkan apa adanya tanpa *p-hacking* atau seleksi hasil.

## 3. Kepatuhan Lisensi
| Komponen | Sumber / Paket | Lisensi |
| :--- | :--- | :--- |
| Kode Eksperimen | `Dino-Drmwn/ocr-preprocessing-benchmark` | MIT |
| Korpus Teks | Project Gutenberg | Public Domain |
| Font Rendering | Liberation Serif & Liberation Sans | SIL OFL 1.1 |
| Preprocessing | OpenCV (`opencv-python`) | Apache-2.0 |
| Mesin OCR | Tesseract 5 & PaddleOCR PP-OCRv5 | Apache-2.0 |
| Metrik Evaluasi | `jiwer` (Apache-2.0), `rapidfuzz` (MIT) | Apache-2.0 / MIT |
