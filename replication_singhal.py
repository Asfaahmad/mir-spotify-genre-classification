#!/usr/bin/env python3
"""
Replikasi pada dataset Singhal dkk. (Tabel 7 artikel).

Menjalankan KNN, SVM, dan Random Forest dengan HYPERPARAMETER DEFAULT pada dataset Kaggle
"Prediction of music genre" (vicsuperman; 50.005 lagu, 10 genre) untuk tiga kumpulan fitur dan dua skema pembagian:
  * A_all13         : 13 fitur (dengan popularity, key, mode, durasi)
  * B_no_popularity : 12 fitur (tanpa popularity)
  * C_nine_audio    : 9 fitur audio tingkat tinggi (seperti penelitian utama)
  * Pembagian 'random' (stratified 80:20) dan 'artist' (StratifiedGroupKFold per artis, fold pertama sebagai data uji)

Praproses: buang baris kosong; tempo '?' dan durasi -1 menjadi NaN lalu diimputasi median di dalam Pipeline;
key dan mode dikodekan; duplikat (artis + judul) dibuang kecuali artis 'empty_field'; tiap baris 'empty_field'
menjadi grupnya sendiri pada pembagian per artis. Ini replikasi dengan model default, BUKAN kode asli Singhal dkk.

Contoh:
    python replication_singhal.py --data data/music_genre.csv --out output/replication_singhal
Dataset: https://www.kaggle.com/vicsuperman/prediction-of-music-genre (berkas CSV tidak disertakan).
"""
import argparse, json, os, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', default='output/replication_singhal')
ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

d = pd.read_csv(a.data).dropna(subset=['music_genre']).copy()
n0 = len(d)
d['tempo'] = pd.to_numeric(d.tempo, errors='coerce')
d.loc[d.duration_ms < 0, 'duration_ms'] = np.nan
d['key'] = d.key.astype('category').cat.codes
d['mode'] = (d['mode'] == 'Major').astype(int)
real = d.artist_name != 'empty_field'
dup = d[real].duplicated(['artist_name', 'track_name'], keep='first')
d = d.drop(d[real][dup].index)
print('baris', n0, '->', len(d))
d['grp'] = np.where(d.artist_name == 'empty_field', -1 - np.arange(len(d)), pd.factorize(d.artist_name)[0])
y = d.music_genre.values

nine = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
sets = {
    'A_all13': ['popularity', 'acousticness', 'danceability', 'duration_ms', 'energy', 'instrumentalness', 'key', 'liveness',
                'loudness', 'mode', 'speechiness', 'tempo', 'valence'],
    'B_no_popularity': ['acousticness', 'danceability', 'duration_ms', 'energy', 'instrumentalness', 'key', 'liveness',
                        'loudness', 'mode', 'speechiness', 'tempo', 'valence'],
    'C_nine_audio': nine,
}

def split(kind):
    if kind == 'random':
        return train_test_split(np.arange(len(d)), test_size=0.2, stratify=y, random_state=a.seed)
    return next(StratifiedGroupKFold(5, shuffle=True, random_state=a.seed).split(d, y, d.grp))

models = {'KNN': lambda: KNeighborsClassifier(),
          'SVM': lambda: SVC(),
          'RF': lambda: RandomForestClassifier(random_state=a.seed, n_jobs=-1)}
rows = []
for sn, cols in sets.items():
    for kind in ['random', 'artist']:
        tr, te = split(kind)
        for mn, mk in models.items():
            t = time.time()
            p = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), mk()).fit(d[cols].values[tr], y[tr])
            pr = p.predict(d[cols].values[te])
            r = dict(feature_set=sn, split=kind, model=mn, n_features=len(cols), n_train=len(tr), n_test=len(te),
                     accuracy=round(accuracy_score(y[te], pr), 4), f1_macro=round(f1_score(y[te], pr, average='macro'), 4))
            rows.append(r)
            print(r, f'{time.time() - t:.0f}s', flush=True)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(a.out, 'replication_results.csv'), index=False)
json.dump(dict(rows_after_cleaning=len(d), seed=a.seed), open(os.path.join(a.out, 'replication_meta.json'), 'w'))
print(res.pivot_table(index=['feature_set', 'split'], columns='model', values='accuracy'))
