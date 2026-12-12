# Model

Classifier HOG/SVM untuk menyaring kandidat koin dilatih seimbang di memori saat aplikasi mulai menggunakan anotasi pada `dataset/coin_samples.json`; file bobot model tidak disimpan di folder ini. Dataset mencakup 4 foto sumber koin, 16 variasi turunan, 22 objek non-koin, dan 2 crop hard-negative. Pengenalan nominal memakai fitur HOG dari area angka di tengah koin yang dinormalisasi ukurannya; radius piksel terkalibrasi menjadi cadangan bila pola tidak meyakinkan. Variasi turunan bukan foto independen, sehingga model tetap perlu foto nyata tambahan.
