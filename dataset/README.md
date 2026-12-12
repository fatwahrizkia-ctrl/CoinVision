# Dataset classifier koin

`coin_samples.json` mencatat 4 foto sumber koin Indonesia (Rp100, Rp200, Rp500,
Rp1.000), 16 variasi turunan untuk perubahan cahaya, skala, dan orientasi, serta
22 contoh objek non-koin. Ada juga 2 crop hard-negative dari chip yang sering
memunculkan lingkaran palsu. Non-koin mencakup tutup botol, chip, kancing, token
permainan, dan tutup logam. Token permainan tetap diberi label non-koin meskipun
bentuk serta tulisannya menyerupai koin.

Anotasi lingkaran berformat `[pusat_x, pusat_y, radius]` dalam piksel. Classifier
HOG/SVM dilatih seimbang di memori saat aplikasi mulai; model tidak disimpan.
Setiap contoh koin juga memiliki label nominal. Untuk pengenalan nominal, area
angka di tengah lingkaran dinormalisasi lalu fitur HOG-nya dibandingkan dengan
contoh tersebut. Ini mengenali pola visual angka/desain, bukan OCR umum yang
membaca teks bebas. Radius yang dikalibrasi dipakai sebagai cadangan saat pola
kurang meyakinkan.

Variasi turunan dibuat dari foto sumber yang sama; ini membantu model menghadapi
perubahan gambar sederhana, tetapi bukan pengganti foto kamera baru. Dataset
tetap kecil dan bukan validasi akurasi. Tambahkan foto koin asli dari sisi,
tahun, cahaya, sudut, jarak, dan latar berbeda serta benda bulat non-koin lain.
Lingkaran yang terpotong tepi gambar sengaja tidak diterima. Catat sumber dan
izin penggunaan gambar dalam laporan.
