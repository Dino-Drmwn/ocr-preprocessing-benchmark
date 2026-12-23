# Audit Status dan Pekerjaan Tersisa

Pembaruan: 17 Desember 2026. Audit ini membedakan kode/protokol yang sudah disiapkan dari eksperimen yang belum dijalankan. Tidak ada hasil OCR atau kesimpulan empiris yang boleh dianggap tersedia sebelum test set selesai diproses.

Validasi yang sudah dilakukan: 5 unit test lulus; `compileall` dan validasi `config.yaml` lulus; smoke test analisis memakai data sintetis menghasilkan n=10 buku, jumlah uji RQ yang diharapkan, dan dua grafik. Smoke test ini memverifikasi jalur analisis, bukan akurasi OCR. Inferensi mesin OCR nyata, pilot, dan test belum dijalankan.

## Yang sudah diperbaiki

- Protokol, `config.yaml`, README, proposal final, dan modul progres memakai satu desain: 100 halaman test dari 10 buku; 10 halaman pilot dari buku terpisah; 10 kondisi citra; tujuh perlakuan P0–P6; dua mesin OCR; 14.000 sel test.
- Renderer, generator degradasi, preprocessing, adaptor OCR, evaluator CER/WER, runner, pencatatan lingkungan, tabel statistik, heatmap CER, dan plot Pareto deskriptif disiapkan dalam `src/`.
- Pengulangan waktu diringkas pada halaman yang sama; karena halaman dikelompokkan dalam buku, inferensi memakai agregat per buku (n=10). Satu buku yang tidak lengkap dikeluarkan utuh dari inferensi, sedangkan grafik/summary deskriptif tetap memakai halaman yang lengkap.
- RQ1: kondisi dirata-ratakan per halaman, halaman dirata-ratakan per buku; Friedman omnibus (Holm 2 uji) dan perbandingan berpasangan P0–P6 (Holm 12 uji CER untuk dua mesin). WER menjadi analisis sekunder dengan keluarga koreksi terpisah.
- RQ2: DG didefinisikan sebagai CER terdegradasi dikurangi CER bersih, lalu dirata-ratakan pada halaman per buku. Tiga level dirata-ratakan per jenis; Holm 6 uji omnibus dan 36 pasangan P0–Pk untuk dua mesin dan tiga jenis degradasi.
- RQ3: waktu diringkas per halaman lalu per buku; Friedman omnibus dikoreksi Holm pada 2 uji dan uji berpasangan pada 12 pasangan. Spearman ΔCER–Δwaktu menggunakan pasangan buku pada tiap mesin/teknik; koreksi Holm 12 korelasi. Pareto hanya deskriptif.
- Warm-up run test kini memakai halaman pilot yang bersih. Adaptor PaddleOCR tidak lagi mengevaluasi array hasil melalui truth value yang ambigu.
- Resume kini hanya melewati sel dengan tiga repeat lengkap dan membuang baris sukses parsial sebelum mengulang sel yang terputus.
- Validasi konfigurasi memeriksa timeout pada pengaturan mesin Tesseract (tempat nilai itu memang didefinisikan), jumlah pengulangan, dan bootstrap. Ukuran efek Wilcoxon kini rank-biserial, bukan konversi perkiraan dari p-value.
- Proposal secara eksplisit menyatakan bahwa hasil belum tersedia, membatasi generalisasi pada citra sintesis Inggris, dan menyebut kemungkinan kontaminasi teks publik pada model OCR pra-latih.

## Wajib dilakukan sebelum klaim hasil

1. Buat lingkungan bersih sesuai versi yang dipatok; pastikan Tesseract 5 dengan bahasa `eng`, PaddlePaddle/PaddleOCR dan model PP-OCRv5 benar-benar terpasang.
2. Jalankan renderer dan degrader untuk pilot; periksa teks yang terpotong, font, hash, kualitas visual, jumlah kata, ID halaman, dan pemisahan buku.
3. Jalankan pilot dengan kedua mesin. Verifikasi format prediksi PaddleOCR pada versi terpasang, urutan baris, keluaran kosong, timeout, retry, stabilitas teks, dan runtime.
4. Tinjau parameter serta protokol hanya dengan pilot. Bekukan config/commit dan rencana analisis sebelum membuka hasil test.
5. Jalankan seluruh test. Pastikan cakupan 14.000 sel, tiga pengulangan runtime, status kegagalan, dan jumlah halaman lengkap. Simpan `results/environment.json`, log, manifest, model/version hash, dan checksum.
6. Tinjau keluaran analisis dengan memeriksa data mentah, distribusi, pasangan halaman, koreksi Holm, CI bootstrap, dan plot. Periksa asumsi serta perilaku pada banyak nilai sama/selisih nol.
7. Baru setelah langkah di atas, isi hasil dan diskusi proposal/presentasi. Jangan mengubah atau mengarang hasil di dokumen sebelum itu.

## Batasan yang tetap perlu disebut

- Citra sintesis tidak menguji artefak scan nyata seperti kemiringan, bayangan, lipatan, bleed-through, atau layout multikolom.
- Korpus hanya prosa cetak Inggris satu kolom. Hasil tidak otomatis berlaku untuk dokumen Indonesia, tabel, tulisan tangan, atau mesin OCR lain.
- Model pretrained mungkin pernah terpapar teks publik yang sama; hal ini tidak dapat dihapus dari desain sekarang.
- Regex deteksi PII hanya pengaman sederhana, bukan jaminan deteksi semua identitas. Dataset tetap harus diperiksa sebelum dibagikan.
- Hak distribusi Project Gutenberg bergantung pada yurisdiksi; simpan ID/tautan dan tinjau ketentuan lokal sebelum mengunggah salinan teks.
- Selisih runtime bergantung pada CPU, sistem, cache, model, dan perangkat lunak. Perbandingan runtime hanya berlaku pada lingkungan yang direkam.
- Inferensi memakai hanya 10 judul yang dipilih tetap; daya terbatas dan tidak mewakili sampel acak semua buku. Banyak halaman dari satu buku tidak boleh dilaporkan sebagai replikasi buku independen.
- Filter gabungan P6 tidak mengisolasi kontribusi tiap tahap. Hasil P6 hanya mengukur urutan pipeline tersebut.

## Status artefak

Kode dan dokumen saat ini adalah protokol serta program eksperimen, bukan laporan hasil. Repositori lokal tidak otomatis tersinkron ke GitHub publik. Belum ada pilot atau test run yang dapat dipakai untuk menyimpulkan metode terbaik.
