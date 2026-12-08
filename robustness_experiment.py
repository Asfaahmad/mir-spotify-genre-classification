#!/usr/bin/env python3
"""
Uji ketahanan hasil (v1.3). Seleksi fitur majority voting kini berada DI DALAM Pipeline (voting_selector.py),
sehingga di-fit ulang pada setiap fold GridSearchCV, bukan sekali sebelum tuning.

Artikel memakai SATU pembagian data (fold pertama StratifiedGroupKFold, seed 42). Skrip ini mengulang
seluruh pipeline pada KELIMA fold (tiap fold bergantian menjadi data uji), sehingga setiap lagu
diuji tepat satu kali. Pada tiap fold: seleksi fitur (voting 3 metode) dan tuning (GridSearchCV)
dilakukan ulang HANYA pada data latih fold tersebut, dengan grid yang sama seperti v1.0.

Keluaran: <out>/robustness_per_fold.csv, robustness_summary.csv, robustness_meta.json

Contoh:
    python robustness_experiment.py --data data/spotify_dataset.csv --out output/robustness
    python robustness_experiment.py --data dataset.csv --genre-mode random10 --genre-seed 7
"""
import argparse, json, os, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, f1_score
import tempfile, shutil
from joblib import Memory
from voting_selector import VotingSelector
CACHE_DIR = tempfile.mkdtemp(prefix='mir_rob_'); MEM = Memory(CACHE_DIR, verbose=0)

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True)
ap.add_argument('--out', default='output/robustness')
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--genre-mode', choices=['first10', 'random10'], default='first10')
ap.add_argument('--genre-seed', type=int, default=42, help='hanya dipakai untuk random10')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SEED = a.seed
FEATURES = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo']
NAMES = ['SVM', 'RF', 'KNN']

# --- data: sama seperti v1.0 (10 genre, buang duplikat track_id lalu artis+judul) ---
df = pd.read_csv(a.data)
counts = df.track_genre.value_counts()
ranked = counts.rename_axis('genre').reset_index(name='n').sort_values(['n', 'genre'], ascending=[False, True])
if a.genre_mode == 'first10':
    genres = ranked.genre.head(10).tolist()
else:
    genres = sorted(np.random.RandomState(a.genre_seed).choice(sorted(counts.index.tolist()), 10, replace=False).tolist())
d = df[df.track_genre.isin(genres)].drop_duplicates(subset=['track_id']).drop_duplicates(subset=['artists', 'track_name'])
d = d.dropna(subset=FEATURES).reset_index(drop=True)
y = LabelEncoder().fit_transform(d.track_genre)
X = d[FEATURES].values
groups = d.artists.fillna('NA').astype(str).values
print('Genre:', genres, '| sampel:', len(d), flush=True)

def make_pipe(name):
    clf = {'SVM': SVC(kernel='rbf', random_state=SEED),
           'RF': RandomForestClassifier(random_state=SEED, n_jobs=-1),
           'KNN': KNeighborsClassifier()}[name]
    return Pipeline([('sel', VotingSelector(random_state=SEED)), ('scaler', StandardScaler()), ('clf', clf)], memory=MEM)

cw = [None, 'balanced']
GRID = {
    'SVM': {'clf__C': [0.1, 1, 10, 100], 'clf__gamma': ['scale', 'auto'], 'clf__class_weight': cw},
    'RF': {'clf__n_estimators': [100, 200, 300], 'clf__max_depth': [None, 10, 20], 'clf__min_samples_split': [2, 5],
           'clf__max_features': ['sqrt', 'log2'], 'clf__class_weight': cw},
    'KNN': {'clf__n_neighbors': [3, 5, 7, 11, 15, 21], 'clf__weights': ['uniform', 'distance'],
            'clf__metric': ['euclidean', 'manhattan']}}

rows = []
outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
for k, (tr, te) in enumerate(outer.split(X, y, groups)):
    assert not (set(groups[tr]) & set(groups[te]))
    Xtr, Xte, ytr, yte, gtr = X[tr], X[te], y[tr], y[te], groups[tr]
    print(f'Fold {k}: latih {len(tr)}, uji {len(te)}', flush=True)
    for n in NAMES:
        t0 = time.time()
        base = make_pipe(n).fit(Xtr, ytr)
        pb = base.predict(Xte)
        gs = GridSearchCV(make_pipe(n), GRID[n], scoring='f1_macro', cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED),
                          n_jobs=-1, refit=True).fit(Xtr, ytr, groups=gtr)
        pt = gs.predict(Xte)
        sup = gs.best_estimator_.named_steps['sel'].support_; feats = [FEATURES[i] for i in range(len(FEATURES)) if sup[i]]
        r = dict(fold=k, model=n, n_train=len(tr), n_test=len(te), n_features=len(feats), features_dropped=','.join(f for f in FEATURES if f not in feats),
                 baseline_acc=round(accuracy_score(yte, pb), 4), baseline_f1_macro=round(f1_score(yte, pb, average='macro'), 4),
                 tuned_acc=round(accuracy_score(yte, pt), 4), tuned_f1_macro=round(f1_score(yte, pt, average='macro'), 4),
                 tuned_f1_weighted=round(f1_score(yte, pt, average='weighted'), 4),
                 best_params=json.dumps({p.replace('clf__', ''): v for p, v in gs.best_params_.items()}))
        rows.append(r)
        print('  ', n, r['baseline_f1_macro'], '->', r['tuned_f1_macro'], f'({time.time() - t0:.0f}s)', flush=True)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(a.out, 'robustness_per_fold.csv'), index=False)
cols = ['baseline_acc', 'baseline_f1_macro', 'tuned_acc', 'tuned_f1_macro', 'tuned_f1_weighted']
summ = res.groupby('model')[cols].agg(['mean', 'std']).round(4)
summ.columns = ['_'.join(c) for c in summ.columns]
summ = summ.reindex(NAMES)
piv = res.pivot(index='fold', columns='model', values='tuned_f1_macro')
summ['folds_best_tuned_f1_macro'] = [int((piv.idxmax(axis=1) == n).sum()) for n in NAMES]
summ.to_csv(os.path.join(a.out, 'robustness_summary.csv'))
import sklearn, sys, platform
json.dump(dict(code_version='v1.3', genre_mode=a.genre_mode, genres=genres, samples=len(d), seed=SEED, python=sys.version.split()[0],
               sklearn=sklearn.__version__, numpy=np.__version__, pandas=pd.__version__, platform=platform.platform()),
          open(os.path.join(a.out, 'robustness_meta.json'), 'w'), indent=1)
shutil.rmtree(CACHE_DIR, ignore_errors=True)
print(summ.to_string())
