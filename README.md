# Klasifikasi Genre Musik berbasis Spotify Audio Features (SVM, Random Forest, KNN)

Kode pendukung artikel *"Klasifikasi Genre Musik Berbasis Spotify Audio Features Menggunakan Komparasi SVM, Random Forest, dan KNN"*
(Asfa Ahmad dan Wildan Suharso; naskah untuk jurnal RABIT, belum terbit — rujukan akan diperbarui setelah terbit).

*English summary:* code for comparing SVM, Random Forest and KNN on the Spotify Tracks Dataset (10 genres), with an artist-grouped
train/test split, majority-voting feature selection, GridSearchCV, bootstrap confidence intervals, McNemar tests, and a multi-seed
artist-leakage experiment.

## Isi repositori

| Berkas | Fungsi |
|---|---|
| `music_genre_classification.ipynb` | Notebook utama: dari memuat data sampai uji McNemar, serta pembuatan gambar dan tabel artikel |
| `music_genre_classification.py` | Skrip utama (v1.3: seleksi fitur di dalam Pipeline; cara paling mudah menjalankan run penuh) |
| `voting_selector.py` | (v1.3) Transformer seleksi fitur majority voting (VarianceThreshold + SelectKBest ANOVA + RFE) untuk dipakai di dalam Pipeline |
| `robustness_experiment.py` | Uji ketahanan pada lima pembagian data (Tabel 9 artikel revisi) |
| `leakage_experiment.py` | Eksperimen kebocoran antar-artis (pembagian per artis vs acak, beberapa seed, hyperparameter default) |
| `replication_singhal.py` | (v1.1) Replikasi pada dataset Singhal dkk. dengan model default (Tabel 7 artikel); dataset: [Kaggle](https://www.kaggle.com/vicsuperman/prediction-of-music-genre), CSV tidak disertakan |
| `compare_results.py` | Membandingkan dua berkas `paper_numbers.json` untuk menguji reproduksi |
| `requirements.txt` | Daftar pustaka dan versi |
| `data/README.md` | Cara mengunduh dataset (berkas CSV **tidak** disertakan) |
| `output/` | Hasil run penuh (`QUICK=False`): tabel CSV, `paper_numbers.json`, gambar, `Tabel_RABIT.docx` |

## Perubahan v1.3 (revisi berdasarkan reviewer)

- Seleksi fitur *majority voting* dipindah ke **dalam Pipeline** (`voting_selector.py`), sehingga di-fit ulang pada setiap fold
  GridSearchCV, validasi silang berulang, *learning curve*, dan uji ketahanan. Pada v1.2 seleksi fitur dijalankan sekali pada seluruh
  data latih sebelum GridSearchCV.
- Hasil: ketujuh fitur yang sama terpilih di kelima fold, sehingga seluruh angka v1.2 tidak berubah (run macOS, lihat
  `output/run_v13_macos.log`). Hanya ablasi yang berubah karena kini memakai validasi silang berulang 3 × 5 dan selisih berpasangan.
- Tambahan pada `paper_numbers.json`: jumlah artis unik, stabilitas seleksi fitur per fold, *bootstrap* per artis (*cluster bootstrap*),
  selisih F1-Macro antar model beserta interval, ukuran efek McNemar, jumlah kombinasi grid, jumlah prediksi per genre, dan skor per fold
  validasi silang berulang.
- `output/robustness/` berasal dari run v1.2 di macOS. Run v1.3 (Linux) memberi SVM dan KNN identik pada kelima fold dan fitur terpilih
  yang sama; Random Forest hanya berbeda karena platform.
- Notebook `music_genre_classification.ipynb` masih versi v1.2; gunakan skrip `.py` untuk versi v1.3.

## Menjalankan

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# siapkan data/spotify_dataset.csv (lihat data/README.md)

# 1) pipeline penuh (QUICK=False) — DIREKOMENDASIKAN dijalankan sebagai skrip agar versi pustaka = interpreter Anda
python music_genre_classification.py            # waktu bergantung perangkat (menit sampai puluhan menit)

# 2) eksperimen kebocoran antar-artis (5 seed)
python leakage_experiment.py --seeds 42 7 123 2024 99 --out output/leakage

# 2b) (v1.1) replikasi pada dataset Singhal dkk. (unduh CSV dari Kaggle dulu)
python replication_singhal.py --data data/music_genre.csv --out output/replication_singhal

# 3) uji reproduksi terhadap hasil acuan
python compare_results.py output/tables/paper_numbers.json <berkas-acuan>/paper_numbers.json --tol 1e-4
```

`music_genre_classification.py` berisi kode yang sama dengan notebook. Notebook (`music_genre_classification.ipynb`) cocok untuk membaca dan
menjalankan sel demi sel; **pastikan kernel Jupyter-nya berasal dari lingkungan yang sama** (mis. `python -m ipykernel install --user --name mir-venv`
lalu pilih kernel itu). Kernel yang berbeda dapat memakai versi pustaka yang berbeda — versi tercatat pada kunci `env` di `paper_numbers.json`.

Jalankan dari folder utama repositori. Lokasi data dapat diubah dengan variabel lingkungan `MIR_DATA`.

### Konfigurasi (sel 1 notebook)

| Flag | Nilai artikel | Arti |
|---|---|---|
| `SEED` | 42 | Seed seluruh proses acak |
| `QUICK` | `False` | `True` hanya untuk uji cepat (grid dan resampling dikecilkan); **jangan dipakai untuk melaporkan hasil** |
| `GROUP_SPLIT` | `True` | Pembagian stratified per artis; `False` = pembagian stratified biasa |
| `DEDUP_ARTIST_TRACK` | `True` | Hapus juga lagu dengan artis + judul sama (selain `track_id`) |
| `GENRE_MODE` | `'first10'` | 10 genre pertama pada urutan dataset; `'random10'` = 10 genre acak |
| `USE_CLASS_WEIGHT` | `True` | `class_weight` ikut dalam grid SVM dan Random Forest |

## Alur singkat

Memuat data → pemilihan 10 genre → deduplikasi → pembagian latih/uji (80:20) → seleksi fitur (majority voting tiga metode, hanya
data latih) → baseline dan tuning (`GridSearchCV`, `f1_macro`, 5-fold; `StandardScaler` di dalam `Pipeline`) → evaluasi pada data
uji (interval kepercayaan bootstrap 95%, validasi silang berulang) → learning curve, feature importance, uji McNemar dengan koreksi
Bonferroni, confusion matrix, tabel per genre.

## Catatan metodologis

- **Genre bukan "terbanyak".** Setiap genre pada dataset berisi 1.000 rekaman, sehingga 10 genre diambil dari urutan abjad pertama
  (acoustic, afrobeat, alt-rock, alternative, ambient, anime, black-metal, bluegrass, blues, brazil), bukan sampel acak dari 114 genre.
  Urutan ini ditetapkan secara eksplisit (jumlah menurun, lalu abjad) agar tidak bergantung pada versi pustaka. Hasil tidak otomatis
  berlaku untuk genre lain.
- **Seleksi fitur dilakukan sekali pada seluruh data latih** (bukan di dalam setiap fold validasi silang). Data uji tidak terpengaruh,
  tetapi skor validasi silang bisa sedikit optimistis.
- **Variance Threshold (0,001) meloloskan seluruh fitur** pada data ini (lihat `output/tables/tabel_feature_selection.csv` dan
  `feature_variance_train` di `paper_numbers.json`). Karena itu keputusan akhir seleksi ditentukan oleh kesepakatan
  `SelectKBest` (ANOVA) dan RFE.
- **Satu pembagian utama (seed 42).** Ketidakpastian dilaporkan lewat interval bootstrap dan validasi silang berulang;
  selisih antar model perlu dibaca bersama interval tersebut.
- **Pembagian per artis** mencegah artis yang sama muncul pada data latih dan uji. `leakage_experiment.py` mengukur besarnya
  selisih terhadap pembagian acak pada beberapa seed (hanya untuk model baseline).
- **Reproduksi.** Hasil dapat berbeda sangat kecil antar versi pustaka dan perangkat (pembulatan numerik, paralelisme).
  Versi yang dipakai pada artikel dicatat otomatis di `paper_numbers.json` (kunci `env`).

## Data dan lisensi

- Data: *Spotify Tracks Dataset* (Kaggle, 2022) — https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset. Ikuti ketentuan
  penggunaan pada halaman dataset. Data tidak didistribusikan ulang di repositori ini.
- Kode: lisensi MIT (lihat `LICENSE`).
