# Data

Berkas CSV **tidak** disertakan di repositori ini (ukuran ±20 MB dan hak distribusi ada pada penyedia dataset).

**Sumber:** Spotify Tracks Dataset (Kaggle) — https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset
(114.000 rekaman, 114 genre, 21 kolom).

## Cara menyiapkan
1. Unduh dataset dari tautan di atas (atau dengan Kaggle CLI: `kaggle datasets download -d maharshipandya/-spotify-tracks-dataset`).
2. Ekstrak, lalu simpan berkas CSV-nya di folder ini dengan nama **`spotify_dataset.csv`**
   (nama berkas bawaan dari Kaggle biasanya `dataset.csv`, ganti namanya).
3. Alternatif: simpan di lokasi lain dan set variabel lingkungan `MIR_DATA`, mis. `export MIR_DATA=/path/ke/dataset.csv`.

Kolom pertama berkas tidak bernama (indeks); kode sudah menanganinya.
