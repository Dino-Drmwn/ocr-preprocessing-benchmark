# Protokol eksperimen dan data management

## Status dan prinsip

Repositori memisahkan pilot dari test berdasarkan sumber buku. Kode dan konfigurasi mendefinisikan eksperimen, sedangkan hasil hanya dianggap ada setelah file observasi dibuat dari run aktual. Jangan menyebut hasil proposal sebagai hasil eksperimen.

## Dataset dan pembagian

Dataset berisi 10 buku test Project Gutenberg dan satu buku pilot yang berbeda. Program memilih 10 segmen prosa 300–420 kata dari masing-masing buku test, dengan lima halaman per keluarga font. Buku pilot menyumbang 10 segmen yang juga seimbang lima-lima. Nomor eBook, judul, URL, checksum berkas unduhan, identitas segmen, dan hash font dicatat.

Sepuluh judul test merupakan sumber tetap yang dipilih untuk benchmark; pemilihan halaman dalam tiap judul memakai seed tetap. Karena judul tidak diacak dari seluruh katalog, inferensi statistik merangkum sepuluh sumber ini dan tidak menyatakan generalisasi ke semua buku.

Project Gutenberg menyatakan status domain publik untuk wilayah Amerika Serikat. Peneliti tetap memeriksa ketentuan hak cipta yang berlaku untuk lokasi penggunaan. Daftar sumber ada di `config.yaml`; perubahan sumber dicatat sebagai perubahan protokol.

## Variabel dan jumlah pengamatan

- Mesin OCR: Tesseract 5 LSTM dan PaddleOCR PP-OCRv5, inferensi CPU satu thread.
- Perlakuan: P0 baseline grayscale, P1 Otsu, P2 adaptive threshold, P3 bilateral, P4 CLAHE, P5 unsharp mask, P6 bilateral → CLAHE → Otsu.
- Kondisi citra: bersih, Gaussian noise σ = 10/25/40, Gaussian blur σ = 1/2/3 px, kontras rendah α = 0,6/0,4/0,2.
- Unit eksperimen dasar: halaman sumber yang diproses di seluruh sel berulang. Karena halaman bersarang dalam buku, unit inferensial adalah ringkasan per buku (10 buku test), bukan 100 halaman dianggap independen.
- 100 × 10 × 7 × 2 = 14.000 sel test. Waktu per sel dihitung dari tiga pengulangan terukur; satu warm-up per mesin dicatat tidak sebagai observasi.
- Outcome primer: CER. WER sekunder. `tprep`, `tOCR` dan jumlahnya `ttotal` dicatat terpisah.

## Bekukan sebelum test

1. Jalankan pilot dan pastikan semua parameter yang akan dipilih ditetapkan hanya dari pilot.
2. Simpan checksum teks, citra, font, `config.yaml`, versi paket, versi Tesseract dan data bahasa, versi model OCR, perangkat keras dan sistem operasi.
3. Minta dosen/peer reviewer memeriksa definisi outcome dan cakupan koreksi Holm. Commit konfigurasi dan analysis plan sebelum test.
4. Setelah test dimulai, jangan ubah parameter preprocessing, degradasi, model atau metrik. Jika perbaikan bug diperlukan, batalkan batch yang terdampak dan dokumentasikan run ulang.
5. Simpan hasil mentah, termasuk teks OCR, status gagal, retry, waktu tiap ulangan, dan urutan eksekusi. Jangan hanya menyimpan ringkasan.

## Analisis yang dipatok

- RQ1: rata-rata CER 10 kondisi per halaman lalu agregasi halaman per buku; Friedman dan Wilcoxon berpasangan pada n=10 buku. Holm untuk 2 omnibus dan 12 perbandingan utama lintas dua mesin. WER sekunder.
- RQ2: DG per halaman = CER degradasi − CER bersih, dirata-ratakan pada tiga tingkat per jenis degradasi lalu per buku. Holm atas 6 uji omnibus dan 36 perbandingan lintas mesin/jenis/teknik. CER absolut dan level keparahan juga dilaporkan.
- RQ3: waktu total dirata-ratakan per kondisi dan halaman lalu per buku; Wilcoxon berpasangan, Holm atas 12 perbandingan lintas dua mesin. Spearman ΔCER terhadap Δwaktu memakai 10 pasangan buku per mesin/teknik, Holm atas 12 korelasi. Frontier Pareto per kondisi sebagai deskripsi.
- CI 95% dihitung dengan bootstrap pada unit buku berpasangan, dengan seed 42 dan jumlah resample di `config.yaml`.
- Laporkan nilai p mentah dan terkoreksi, jumlah buku/halaman lengkap, median dan IQR, arah selisih, CI, rank-biserial r, Kendall W, jumlah kegagalan dan analisis sensitivitas.

## Privasi dan keterbatasan

Tidak ada subjek manusia atau dokumen pribadi. Filter pola PII hanya pengaman tambahan, bukan jaminan mendeteksi semua PII. Buku publik tetap diperiksa sumbernya. Log harus menghindari nama akun/path mesin jika proyek dibagikan. Eksekusi OCR lokal tidak berarti proses unduh paket/model juga offline. PaddleOCR dapat mengunduh bobot model saat pertama kali dipakai; setelah cache tersedia, inferensi citra berlangsung lokal.

## Batas validitas

Perbedaan font dan renderer dapat memengaruhi gambar. Catat file dan hash font, Pillow, OpenCV dan OS. Degradasi sintetis tidak mencakup variasi pemindaian nyata. Dokumen Inggris dan model pra-latih memiliki batas domain dan potensi kontaminasi data publik. Benchmark ini tidak membuktikan kinerja pada dokumen Indonesia atau sistem produksi.
