# COINVISION

**Sistem kamera live untuk mendeteksi koin dan memperkirakan nominal Rupiah berbasis pengolahan citra digital menggunakan OpenCV.**

CoinVision menggunakan kamera browser secara live melalui WebRTC. Hough Circle Transform mencari kandidat berbentuk lingkaran dengan ambang yang lebih sensitif; classifier HOG/SVM menyaring benda non-koin. Nominal dikenali terutama dari pola visual angka di tengah koin yang dinormalisasi ukurannya, sehingga perubahan jarak kamera tidak langsung mengubah ukuran fitur. Jika pola tidak dikenali dengan cukup yakin, sistem memakai radius piksel yang dikalibrasi sebagai cadangan. Dataset berisi 4 foto sumber koin, 16 variasi turunan, 22 objek non-koin, dan 2 crop hard-negative; model tetap eksperimental dan perlu diverifikasi manual.

## Fitur

- Kamera browser live dengan panel hasil deteksi, grayscale, Gaussian Blur, dan Canny.
- Penyaringan kandidat koin menggunakan classifier visual eksperimental.
- Pengenalan pola angka di tengah koin untuk nominal 100, 200, 500, dan 1.000 dari crop yang ukurannya dinormalisasi.
- Ambang Hough awal yang lebih sensitif untuk membantu menemukan koin samar/kecil.
- Hitung jumlah koin per nominal serta estimasi total Rupiah.
- Pengaturan Hough, blur, rentang Canny, radius acuan tiap nominal, dan toleransi.
- Koin yang pola visualnya ambigu dan radius cadangannya tidak cocok ditandai `?` dan tidak masuk total.
- Gambar beranotasi tersimpan otomatis ke `hasil/` satu kali per kejadian deteksi.

## Struktur project

```text
PROJECT_UAS_COINVISION/
├── README.md
├── requirements.txt
├── app.py
├── dataset/       # Contoh berlabel dan anotasi classifier eksperimental
├── images/        # Aset visual tambahan untuk laporan/presentasi
├── models/        # Classifier dilatih saat aplikasi berjalan; bobot tidak disimpan
├── hasil/         # Hasil deteksi otomatis
├── src/
│   ├── __init__.py
│   ├── main.py
│   ├── preprocessing.py
│   ├── detection.py
│   ├── classification.py
│   └── live_camera.py
└── tests/
    └── test_pipeline.py
```

Folder dataset, images, models, dan hasil memiliki README kecil yang menjelaskan kegunaannya. Dataset berisi foto koin, variasi hasil transformasi, dan benda non-koin untuk uji dasar; variasi bukan foto kamera independen. Foto tambahan sebaiknya milik pengguna atau digunakan dengan izin.

## Instalasi di Windows / VS Code

Disarankan menggunakan Python 3.11 atau 3.12 agar ketersediaan wheel OpenCV dan dependensi Streamlit luas. Buka terminal di folder project:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika PowerShell menolak aktivasi, jalankan perintah `.\.venv\Scripts\python.exe` secara langsung sebagai pengganti `python`.

## Menjalankan aplikasi

```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py --server.address=127.0.0.1
```

Streamlit akan menampilkan alamat lokal aplikasi di terminal. Buka alamat tersebut pada browser di komputer ini, izinkan akses kamera, lalu tekan **START**. Setelah koin terdeteksi, klik **Unduh foto hasil deteksi** untuk menyimpan frame terbaru beserta lingkaran dan label deteksinya dalam format JPG. Aplikasi berjalan secara lokal di komputer ini.

## Penggunaan dan kalibrasi nominal

1. Letakkan koin datar, terpisah, dan sejajar kamera dengan latar kontras.
2. Tekan **START** dan izinkan akses kamera.
3. Jaga koin tetap utuh dan terlihat jelas. Pengenalan pola visual menyesuaikan
   ukuran crop, jadi tidak memerlukan jarak kamera tetap.
4. Kalibrasikan radius piksel sebagai cadangan jika pola nominal tidak dikenali.
   Angka awal di sidebar hanya nilai contoh agar UI dapat dijalankan; bukan
   ukuran resmi atau kalibrasi.
5. Atur radius Hough, jarak antarpusat, serta toleransi hingga lingkaran sesuai.
6. Verifikasi setiap prediksi dan total secara manual. Hentikan lalu mulai ulang
   stream jika parameter kamera diubah.

Pengenalan visual nominal dilatih pada satu foto untuk tiap nominal. Seri/tahun
koin dengan font, relief, atau sisi berbeda bisa gagal dikenali; fallback radius
dipengaruhi jarak, zoom, resolusi, dan sudut sehingga perlu kalibrasi.

Nilai `param2` Hough yang lebih rendah membantu mendeteksi lingkaran samar,
tetapi juga menambah kandidat palsu. Filter visual menyaring kandidat tersebut.
Fitur HOG membandingkan pola visual area angka di tengah koin pada crop yang
dinormalisasi ukurannya; ini bukan OCR umum yang membaca teks bebas. Jika pola
tidak cukup mirip dengan contoh, estimasi nominal memakai diameter lingkaran
yang dikalibrasi dalam piksel.

## Alur metode

```text
Kamera browser → WebRTC → frame video
                            ↓
                    Grayscale → Gaussian Blur
                            ├──→ Canny
                            └──→ Hough Circle candidates
                                      ↓
                             HOG/SVM coin filter
                                      ↓
                         HOG pola angka (crop normalisasi)
                                      ↓ jika tidak yakin
                      calibrated radius fallback
                                      ↓
                  annotated result → save to hasil/
```

1. **Grayscale dan Gaussian Blur**: setiap frame RGB dikonversi menjadi satu kanal intensitas, lalu dihaluskan untuk mengurangi noise.
2. **Canny**: disediakan dalam pipeline dasar serta dijelaskan sebagai tahap analisis tepi; Hough menghitung gradien internalnya pada citra grayscale yang di-blur.
3. **Hough Circle Transform**: menghasilkan pusat dan radius. `dp` mengatur resolusi akumulator, `minDist` jarak antarpusat, `param1` ambang atas Canny internal Hough, `param2` ambang akumulator, dan `minRadius`/`maxRadius` membatasi radius.
4. **Filter koin**: HOG/SVM membandingkan tekstur, relief, dan ukiran kandidat dengan potongan gambar berlabel pada `dataset/coin_samples.json`.
5. **Pengenalan nominal**: area angka di tengah crop koin dinormalisasi lalu fitur HOG-nya dibandingkan dengan contoh Rp100, Rp200, Rp500, dan Rp1.000. Jika jarak fitur terlalu besar atau hasil ambigu, sistem memakai estimasi cadangan berdasarkan radius piksel. HOG bukan OCR umum dan belum mengenali seri/desain koin yang tidak ada di dataset.

Setelah koin terdeteksi stabil selama beberapa frame, satu gambar beranotasi disimpan ke `hasil/`. Penyimpanan dipersenjatai kembali setelah tidak ada koin terdeteksi beberapa frame, agar tidak menyimpan salinan di setiap frame video.

## Pengujian

Jalankan pengujian otomatis:

```powershellx`x`
python -m unittest discover -s tests -v
```

Tes otomatis memeriksa citra sintetis, seluruh foto koin/non-koin di dataset, pengenalan nominal saat gambar diubah skalanya, dan fallback radius. Ini bukan pengganti pengujian kamera langsung atau validasi pada kumpulan foto yang beragam. Uji setidaknya tiga kondisi:

| Skenario | Kondisi input | Hal yang diamati |
|---|---|---|
| 1 | Satu koin dari tiap nominal, kamera tetap | Radius aktual yang diamati, hasil label, ketepatan lingkaran |
| 2 | Beberapa nominal dan jumlah koin diketahui | Counts, estimasi total, hasil benar/salah |
| 3 | Cahaya berubah, koin miring/berdekatan, atau jarak kamera berubah | Kegagalan deteksi dan pengaruh parameter/toleransi |

Catat jenis/tahun koin, jarak kamera, radius acuan, nilai parameter, jumlah/nominal yang diharapkan, serta hasil aktual. Jangan mengklaim akurasi sebelum diuji pada dataset koin berlabel yang memadai.

## Batasan

- Nominal utama dikenali dari pola visual area angka pada satu foto contoh per nilai; koin yang terbalik, terhalang, atau memiliki desain berbeda dapat tidak dikenali.
- Jika pengenalan visual tidak yakin, nominal memakai radius dalam piksel dan nilai acuan manual. Radius dipengaruhi jarak, zoom, sudut, serta resolusi.
- Nilai awal kalibrasi tidak didasarkan pada pengukuran resmi; pengguna perlu mengkalibrasi dan memvalidasi fallback radius yang digunakan.
- Hough dapat melewatkan atau menambahkan lingkaran palsu pada pantulan, objek bertumpuk, latar bertekstur, atau blur gerak.
- Classifier HOG/SVM dilatih seimbang saat aplikasi mulai dari 4 foto sumber koin, 16 variasi turunan, 22 objek non-koin, dan 2 crop hard-negative. Variasi turunan bukan data foto independen; kondisi kamera/seri koin baru tetap dapat menghasilkan false positive atau false negative.
- Pengenalan nominal memiliki satu foto contoh per nilai dan berbasis pola HOG, bukan OCR umum; tampilan seri/tahun koin lain dapat menghasilkan nominal salah atau tidak dikenal.
- Lingkaran yang terpotong tepi gambar diabaikan; tempatkan koin utuh di dalam frame.
- Frame kamera diproses pada komputer ini. Gambar beranotasi dari kejadian deteksi tersimpan otomatis di `hasil/`; frame lain tidak disimpan.

## Atribusi dan integritas akademik

- OpenCV, NumPy, Streamlit, dan Streamlit-WebRTC digunakan sesuai peran pada `requirements.txt`.
- Metode yang digunakan adalah OpenCV klasik, classifier HOG/SVM lokal, dan kalibrasi manual; project ini tidak memuat model pretrained.
- Bantuan AI digunakan untuk menyusun kerangka kode dan dokumentasi awal. Mahasiswa perlu membaca, menguji, menyesuaikan kode, mencatat penggunaan bantuan ini sesuai format dosen, dan memastikan laporan serta hasil pengujian mencerminkan pekerjaan/pemahaman sendiri.

## Ringkasan modul

- `app.py`: antarmuka Streamlit, kontrol kamera, kalibrasi nominal, dan ringkasan.
- `src/preprocessing.py`: grayscale, Gaussian Blur, dan Canny.
- `src/detection.py`: konfigurasi, deteksi Hough, dan anotasi.
- `src/classification.py`: fallback perkiraan nominal dari radius acuan dan ringkasan total.
- `src/coin_filter.py`: classifier visual HOG/SVM untuk menyaring non-koin dan mencocokkan pola angka nominal.
- `src/live_camera.py`: frame callback WebRTC dan pertukaran hasil thread-safe.
- `src/main.py`: pipeline yang menghubungkan tahapan citra.
- `tests/test_pipeline.py`: pengujian pipeline dan classifier dengan input terkontrol.
