#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v1.3: seleksi fitur majority voting dipindah ke DALAM Pipeline (voting_selector.py), sehingga di-fit ulang pada setiap fold
GridSearchCV, validasi silang, dan learning curve. Ditambah: bootstrap per artis, selisih F1 berpasangan, jumlah artis unik.
(v1.2 dan sebelumnya: versi skrip dari music_genre_classification.ipynb.) Jalankan dari folder utama repositori:
    python music_genre_classification.py
Skrip memakai interpreter yang Anda panggil (mis. .venv/bin/python3), sehingga versi pustaka tidak tertukar dengan kernel Jupyter.
Hasil ditulis ke folder output/. Atur QUICK/GROUP_SPLIT dan flag lain di bagian CELL 1."""
import matplotlib
matplotlib.use('Agg')   # tanpa jendela grafik

# ═══ CELL 1 │ IMPORT + KONFIGURASI ═══════════════════════════════════════
import os, json, warnings, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from sklearn.model_selection import (StratifiedKFold, StratifiedGroupKFold,
                                     GridSearchCV, learning_curve, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, matthews_corrcoef, confusion_matrix,
                             classification_report)
warnings.filterwarnings('ignore')
import tempfile, shutil
from joblib import Memory
from voting_selector import VotingSelector
CACHE_DIR = tempfile.mkdtemp(prefix='mir_cache_'); MEM = Memory(CACHE_DIR, verbose=0)   # seleksi fitur di-cache per fold

SEED = 42
QUICK = False                 # True = uji cepat
GROUP_SPLIT = True            # split per artis (anti artist-leakage)
DEDUP_ARTIST_TRACK = True     # dedup artis+judul selain track_id
DROP_MULTI_GENRE = False      # True = buang lagu yang muncul di >1 genre terpilih
GENRE_MODE = 'first10'        # 'first10' | 'random10'
USE_CLASS_WEIGHT = True
N_BOOT = 100 if QUICK else 1000
PERM_REPEATS = 3 if QUICK else 10

DATA_PATH = os.environ.get('MIR_DATA', 'data/spotify_dataset.csv')   # lokasi file CSV (lihat README)
DATA_URL = 'https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset'
FEATURES = ['danceability','energy','loudness','speechiness','acousticness',
            'instrumentalness','liveness','valence','tempo']
os.makedirs('output/figures', exist_ok=True); os.makedirs('output/tables', exist_ok=True)
np.random.seed(SEED); S = {}      # S = ringkasan angka untuk artikel
import sys, platform, scipy, sklearn, matplotlib
S['env'] = {'code_version': 'v1.3', 'python': sys.version.split()[0], 'platform': platform.platform(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__, 'matplotlib': matplotlib.__version__,
            'seaborn': sns.__version__, 'SEED': SEED, 'QUICK': QUICK, 'GROUP_SPLIT': GROUP_SPLIT,
            'DEDUP_ARTIST_TRACK': DEDUP_ARTIST_TRACK, 'GENRE_MODE': GENRE_MODE, 'USE_CLASS_WEIGHT': USE_CLASS_WEIGHT}
plt.rcParams.update({'figure.dpi':100,'savefig.dpi':300,'savefig.bbox':'tight'})
print('sklearn OK | QUICK =', QUICK, '| GROUP_SPLIT =', GROUP_SPLIT)

# ═══ CELL 2 │ LOAD DATA + VALIDASI ═══════════════════════════════════════
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f'Dataset tidak ditemukan: {DATA_PATH}. Unduh dari {DATA_URL} dan simpan sebagai '
                            'data/spotify_dataset.csv (atau set variabel lingkungan MIR_DATA).')
df = pd.read_csv(DATA_PATH); src = DATA_PATH
print(f'Sumber: {src} | {df.shape[0]:,} baris x {df.shape[1]} kolom | {df.track_genre.nunique()} genre')
print('Rekaman per genre (min/maks):', df.track_genre.value_counts().min(), '/', df.track_genre.value_counts().max())
print('Missing audio features:', int(df[FEATURES].isnull().sum().sum()))
dup_raw = int(df.track_id.duplicated().sum())
print(f'Duplikat track_id pada dataset MENTAH: {dup_raw:,} ({dup_raw/len(df)*100:.2f}%)')
S.update(raw_rows=len(df), raw_genres=int(df.track_genre.nunique()), raw_dup_track_id=dup_raw,
         raw_dup_pct=round(dup_raw/len(df)*100,2))
df[FEATURES].describe().round(4).to_csv('output/tables/tabel_statistik_deskriptif.csv')

# ═══ CELL 3 │ SELEKSI GENRE + DEDUPLIKASI (dengan pelaporan jujur) ═══════
counts = df.track_genre.value_counts()
# Urutan genre dibuat DETERMINISTIK: jumlah menurun, lalu nama genre menaik. Tanpa tie-break eksplisit, urutan genre yang
# jumlahnya sama dapat berbeda antar versi pandas/numpy dan platform, sehingga 10 genre yang terpilih bisa ikut berbeda.
ranked = counts.rename_axis('genre').reset_index(name='n').sort_values(['n', 'genre'], ascending=[False, True])
if GENRE_MODE == 'first10':
    top_genres = ranked.genre.head(10).tolist()
    print('CATATAN: semua genre berjumlah sama, sehingga 10 genre = 10 genre pertama secara alfabet (bukan "terbanyak").')
else:
    top_genres = sorted(np.random.RandomState(SEED).choice(sorted(counts.index.tolist()), 10, replace=False).tolist())
assert len(top_genres) == 10
print('Genre terpilih:', top_genres)
df_sel = df[df.track_genre.isin(top_genres)].copy()
n0 = len(df_sel)
multi = df_sel.groupby('track_id').track_genre.nunique()
n_multi = int((multi > 1).sum())
print(f'Rekaman terpilih: {n0:,} | track_id muncul di >1 genre terpilih: {n_multi}')
if DROP_MULTI_GENRE:
    df_sel = df_sel[~df_sel.track_id.isin(multi[multi > 1].index)]
df_sel = df_sel.drop_duplicates(subset=['track_id']); n1 = len(df_sel)
if DEDUP_ARTIST_TRACK:
    df_sel = df_sel.drop_duplicates(subset=['artists','track_name'])
n2 = len(df_sel)
df_sel = df_sel.dropna(subset=FEATURES).reset_index(drop=True); n3 = len(df_sel)
print(f'Duplikat track_id dihapus : {n0-n1}')
print(f'Duplikat artis+judul dihapus: {n1-n2}')
print(f'Sampel akhir: {n3:,}')
dist = df_sel.track_genre.value_counts()
print(dist.to_string()); print(f'Rasio imbalance: {dist.max()}/{dist.min()} = {dist.max()/dist.min():.2f}:1')
S.update(selected_genres=top_genres, rows_selected=n0, dup_track_id_selected=n0-n1,
         dup_artist_track_selected=n1-n2, final_samples=n3, imbalance_ratio=round(dist.max()/dist.min(),2),
         min_genre=dist.idxmin(), min_genre_n=int(dist.min()), max_genre=dist.idxmax(), max_genre_n=int(dist.max()))
dist.rename('Jumlah').to_frame().assign(**{'Persen':(dist/dist.sum()*100).round(2)}).to_csv('output/tables/tabel_distribusi_genre.csv')

# ═══ CELL 4 │ OUTLIER (IQR) + KORELASI + PCA ════════════════════════════
rows = []
for f in FEATURES:
    q1, q3 = df_sel[f].quantile([.25,.75]); iqr = q3-q1
    m = (df_sel[f] < q1-1.5*iqr) | (df_sel[f] > q3+1.5*iqr)
    rows.append({'Feature':f,'Q1':q1,'Q3':q3,'IQR':iqr,'N Outlier':int(m.sum()),'Pct %':round(m.mean()*100,2)})
out_df = pd.DataFrame(rows).set_index('Feature'); print(out_df.round(4).to_string())
any_out = int(df_sel[FEATURES].apply(lambda c: (c < c.quantile(.25)-1.5*(c.quantile(.75)-c.quantile(.25))) |
                                     (c > c.quantile(.75)+1.5*(c.quantile(.75)-c.quantile(.25)))).any(axis=1).sum())
print(f'Baris dengan outlier >=1 fitur: {any_out:,} ({any_out/len(df_sel)*100:.2f}%)')
out_df.to_csv('output/tables/tabel_analisis_outlier.csv')
S.update(outlier_rows=any_out, outlier_pct=round(any_out/len(df_sel)*100,2),
         outlier_pct_by_feature=out_df['Pct %'].to_dict())
corr = df_sel[FEATURES].corr()
pairs = {f'{FEATURES[i]} vs {FEATURES[j]}': round(corr.iloc[i,j],3)
         for i in range(9) for j in range(i+1,9) if abs(corr.iloc[i,j]) > .5}
print('Korelasi |r|>0.5:', pairs); S['high_corr_pairs'] = pairs
pca = PCA(2).fit(StandardScaler().fit_transform(df_sel[FEATURES]))
S['pca_2comp_var_pct'] = round(pca.explained_variance_ratio_.sum()*100,2)
print('Variansi 2 komponen PCA (%):', S['pca_2comp_var_pct'])

# ═══ CELL 5 │ SPLIT TRAIN-TEST (SEBELUM SELEKSI FITUR) ══════════════════
le = LabelEncoder(); y = le.fit_transform(df_sel.track_genre); CLASSES = list(le.classes_)
X_raw = df_sel[FEATURES].values
groups = df_sel.artists.fillna('NA').astype(str).values
if GROUP_SPLIT:
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X_raw, y, groups))
else:
    tr, te = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
Xtr_raw, Xte_raw, ytr, yte, gtr = X_raw[tr], X_raw[te], y[tr], y[te], groups[tr]
print(f'Train {len(tr):,} ({len(tr)/len(y)*100:.1f}%) | Test {len(te):,} ({len(te)/len(y)*100:.1f}%)')
print('Artis yang ada di train DAN test:', len(set(groups[tr]) & set(groups[te])))
S.update(n_train=len(tr), n_test=len(te), artists_overlap=len(set(groups[tr]) & set(groups[te])), group_split=GROUP_SPLIT,
         artists_total=len(set(groups)), artists_train=len(set(groups[tr])), artists_test=len(set(groups[te])),
         test_support_per_genre={CLASSES[c]: int((y[te]==c).sum()) for c in range(len(CLASSES))})
print('Artis unik total/latih/uji:', S['artists_total'], S['artists_train'], S['artists_test'])

def cv_splitter(seed=SEED):
    return StratifiedGroupKFold(5, shuffle=True, random_state=seed) if GROUP_SPLIT else StratifiedKFold(5, shuffle=True, random_state=seed)
def cv_iter(X, yy, g, seed=SEED): return list(cv_splitter(seed).split(X, yy, g))

# ═══ CELL 6 │ SELEKSI FITUR (3 METODE + VOTING, HANYA DATA LATIH) ════════
# Tabel ini DESKRIPTIF (seleksi pada seluruh data latih). Model memakai VotingSelector di dalam Pipeline (CELL 7).
vs_full = VotingSelector(rfe_estimators=50 if QUICK else 100, random_state=SEED).fit(Xtr_raw, ytr)
sel = pd.DataFrame({'VarianceThreshold': vs_full.vt_, 'SelectKBest': vs_full.skb_, 'RFE': vs_full.rfe_}, index=FEATURES)
sel['Votes'] = sel[['VarianceThreshold','SelectKBest','RFE']].sum(axis=1); sel['Selected'] = (sel.Votes >= 2).astype(int)
skb = SelectKBest(f_classif, k=7).fit(Xtr_raw, ytr)
# Stabilitas: berapa kali tiap fitur terpilih pada 5 fold validasi silang (data latih fold saja)
stab = np.zeros(len(FEATURES), int)
for a_, b_ in cv_iter(Xtr_raw, ytr, gtr):
    stab += VotingSelector(rfe_estimators=50 if QUICK else 100, random_state=SEED).fit(Xtr_raw[a_], ytr[a_]).support_.astype(int)
sel['Terpilih_di_5_fold_CV'] = stab
print(sel.to_string())
FEAT_SEL = [f for f in FEATURES if sel.loc[f,'Selected']==1]; FEAT_DROP = [f for f in FEATURES if f not in FEAT_SEL]
idx_sel = [FEATURES.index(f) for f in FEAT_SEL]
print('Terpilih:', FEAT_SEL, '| Dibuang:', FEAT_DROP)
anova = pd.DataFrame({'F':skb.scores_, 'p':skb.pvalues_}, index=FEATURES).sort_values('F', ascending=False)
anova['p<0.05'] = anova.p < .05; print(anova.round(6).to_string())
sel.to_csv('output/tables/tabel_feature_selection.csv'); anova.to_csv('output/tables/tabel_anova.csv')
S['feature_votes'] = sel.to_dict('index')
S['feature_variance_train'] = pd.Series(Xtr_raw.var(axis=0), index=FEATURES).round(5).to_dict()   # relevan untuk VarianceThreshold
S.update(features_selected=FEAT_SEL, features_dropped=FEAT_DROP, anova_F=anova.F.round(2).to_dict(),
         anova_all_significant=bool(anova['p<0.05'].all()))
Xtr, Xte = Xtr_raw, Xte_raw   # v1.3: seleksi fitur dilakukan oleh Pipeline
S['feature_selection_stability_cv5'] = dict(zip(FEATURES, stab.tolist()))

# ═══ CELL 7 │ MODEL, BASELINE, DUMMY, ABLASI FITUR ══════════════════════
def make_pipe(name, select=True):
    clf = {'SVM': SVC(kernel='rbf', probability=True, random_state=SEED),
           'RF':  RandomForestClassifier(random_state=SEED, n_jobs=-1),
           'KNN': KNeighborsClassifier()}[name]
    steps = ([('sel', VotingSelector(rfe_estimators=50 if QUICK else 100, random_state=SEED))] if select else []) + \
            [('scaler', StandardScaler()), ('clf', clf)]
    return Pipeline(steps, memory=MEM)   # seleksi fitur + scaler di-fit per fold, tanpa leakage
NAMES = ['SVM','RF','KNN']

def metrics(est, X, yy):
    p = est.predict(X); pr = est.predict_proba(X)
    return {'Accuracy':accuracy_score(yy,p), 'Precision_macro':precision_score(yy,p,average='macro'),
            'Recall_macro':recall_score(yy,p,average='macro'), 'F1_macro':f1_score(yy,p,average='macro'),
            'F1_weighted':f1_score(yy,p,average='weighted'), 'MCC':matthews_corrcoef(yy,p),
            'ROC_AUC_macro_OvR':roc_auc_score(yy, pr, multi_class='ovr', average='macro')}, p, pr

dummy = DummyClassifier(strategy='stratified', random_state=SEED).fit(Xtr, ytr)
m_dummy, _, _ = metrics(dummy, Xte, yte)
base, base_pred, base_proba = {}, {}, {}
for n in NAMES:
    base[n] = make_pipe(n).fit(Xtr, ytr)
res_base = {'Dummy': m_dummy}
for n in NAMES:
    res_base[n], base_pred[n], base_proba[n] = metrics(base[n], Xte, yte)
tab_base = pd.DataFrame(res_base).T.round(4); print(tab_base.to_string()); tab_base.to_csv('output/tables/tabel_baseline.csv')

# Ablasi: apakah membuang fitur membantu? (CV pada data latih, RF default)
def cv_f1(model_name, X, select, reps=1):
    sc = []
    for r in range(reps):
        for a, b in cv_iter(X, ytr, gtr, SEED+r):
            e = make_pipe(model_name, select).fit(X[a], ytr[a]); sc.append(f1_score(ytr[b], e.predict(X[b]), average='macro'))
    return np.array(sc)
abl = {'9 fitur':cv_f1('RF', Xtr_raw, False, 3), 'seleksi fitur di dalam pipeline':cv_f1('RF', Xtr_raw, True, 3)}
for k, v in abl.items(): print(f'Ablasi RF {k}: F1-macro CV = {v.mean():.4f} ± {v.std():.4f}')
S['ablation_cv_f1macro'] = {k: [round(v.mean(),4), round(v.std(),4)] for k, v in abl.items()}
dif = abl['seleksi fitur di dalam pipeline'] - abl['9 fitur']; tcrit = stats.t.ppf(.975, len(dif)-1)
S['ablation_paired_diff'] = {'mean': round(dif.mean(),4), 'ci95': [round(dif.mean()-tcrit*dif.std(ddof=1)/np.sqrt(len(dif)),4),
                             round(dif.mean()+tcrit*dif.std(ddof=1)/np.sqrt(len(dif)),4)], 'n_fold': int(len(dif))}
print('Selisih berpasangan (seleksi - 9 fitur):', S['ablation_paired_diff'])
S['baseline_test'] = tab_base.to_dict('index')

# ═══ CELL 8 │ TUNING (GridSearchCV, f1_macro, Pipeline) ══════════════════
cw = [None, 'balanced'] if USE_CLASS_WEIGHT else [None]
GRID = {
 'SVM': {'clf__C':[0.1,1,10,100] if not QUICK else [1,10], 'clf__gamma':['scale','auto'] if not QUICK else ['scale'],
         'clf__class_weight':cw},
 'RF':  {'clf__n_estimators':[100,200,300] if not QUICK else [50], 'clf__max_depth':[None,10,20] if not QUICK else [None,10],
         'clf__min_samples_split':[2,5] if not QUICK else [2], 'clf__max_features':['sqrt','log2'] if not QUICK else ['sqrt'],
         'clf__class_weight':cw},
 'KNN': {'clf__n_neighbors':[3,5,7,11,15,21] if not QUICK else [5,21], 'clf__weights':['uniform','distance'],
         'clf__metric':['euclidean','manhattan']}}
from sklearn.model_selection import ParameterGrid
S['grid_size'] = {n: len(ParameterGrid(GRID[n])) for n in NAMES}; S['grid_fits'] = {n: 5*S['grid_size'][n] for n in NAMES}
print('Kombinasi grid:', S['grid_size'], '| fit:', S['grid_fits'])
tuned, tuned_cv, best_params = {}, {}, {}
for n in NAMES:
    t0 = time.time()
    gs = GridSearchCV(make_pipe(n), GRID[n], scoring='f1_macro', cv=cv_splitter(), n_jobs=-1, refit=True)
    gs.fit(Xtr, ytr, groups=gtr) if GROUP_SPLIT else gs.fit(Xtr, ytr)
    tuned[n], tuned_cv[n], best_params[n] = gs.best_estimator_, gs.best_score_, gs.best_params_
    print(f'{n}: CV F1-macro = {gs.best_score_:.4f} | {gs.best_params_} | {time.time()-t0:.0f}s')
res_tuned, tuned_pred, tuned_proba = {}, {}, {}
for n in NAMES: res_tuned[n], tuned_pred[n], tuned_proba[n] = metrics(tuned[n], Xte, yte)
tab_tuned = pd.DataFrame(res_tuned).T.round(4); print(tab_tuned.to_string()); tab_tuned.to_csv('output/tables/tabel_tuned.csv')
delta = pd.DataFrame({'F1w_awal':[res_base[n]['F1_weighted'] for n in NAMES], 'F1w_akhir':[res_tuned[n]['F1_weighted'] for n in NAMES],
                      'F1m_awal':[res_base[n]['F1_macro'] for n in NAMES], 'F1m_akhir':[res_tuned[n]['F1_macro'] for n in NAMES]}, index=NAMES)
delta['Δ_F1w'] = delta.F1w_akhir - delta.F1w_awal; delta['Δ_F1m'] = delta.F1m_akhir - delta.F1m_awal
delta['Konfigurasi'] = [str({k.replace('clf__',''):v for k,v in best_params[n].items()}) for n in NAMES]
print(delta.round(4).to_string()); delta.round(4).to_csv('output/tables/tabel_dampak_tuning.csv')
S['features_selected_tuned'] = {n: [FEATURES[i] for i in np.where(tuned[n].named_steps['sel'].support_)[0]] for n in NAMES}
print('Fitur pada model tuned:', S['features_selected_tuned'])
S.update(tuned_test=tab_tuned.to_dict('index'), tuning_delta=delta.round(4).to_dict('index'),
         tuned_cv_f1macro={n: round(tuned_cv[n],4) for n in NAMES})

# ═══ CELL 9 │ KETIDAKPASTIAN: CV BERULANG + BOOTSTRAP CI (DATA UJI) ═════
rep = {}
for n in NAMES:
    sc = []
    for r in range(1 if QUICK else 3):
        for a, b in cv_iter(Xtr, ytr, gtr, SEED+r):
            from sklearn.base import clone
            e = clone(tuned[n]).fit(Xtr[a], ytr[a]); sc.append(f1_score(ytr[b], e.predict(Xtr[b]), average='macro'))
    rep[n] = np.array(sc); print(f'{n}: F1-macro CV berulang = {rep[n].mean():.4f} ± {rep[n].std():.4f} (n={len(sc)})')
rng = np.random.RandomState(SEED); ci = {}
for n in NAMES:
    bs = [f1_score(yte[i], tuned_pred[n][i], average='macro') for i in (rng.randint(0, len(yte), len(yte)) for _ in range(N_BOOT))]
    ci[n] = [round(float(np.percentile(bs,2.5)),4), round(float(np.percentile(bs,97.5)),4)]
    print(f'{n}: F1-macro uji = {res_tuned[n]["F1_macro"]:.4f}  95% CI {ci[n]}')
S['cv_repeated_f1macro'] = {n:[round(rep[n].mean(),4), round(rep[n].std(),4)] for n in NAMES}; S['bootstrap_ci_f1macro'] = ci
S['cv_repeated_scores'] = {n: [round(float(v),4) for v in rep[n]] for n in NAMES}   # 15 nilai per model (Gambar boxplot)
# Bootstrap per ARTIS (cluster bootstrap): artis di data uji diambil ulang, seluruh lagunya ikut. Lebih tepat karena lagu satu artis berkorelasi.
gte = groups[te]; art = np.unique(gte); art_idx = {a_: np.where(gte == a_)[0] for a_ in art}
rng = np.random.RandomState(SEED); ci_g = {n: [] for n in NAMES}; dpairs = [('RF','SVM'),('RF','KNN'),('SVM','KNN')]
d_ind = {p: [] for p in dpairs}; d_grp = {p: [] for p in dpairs}
rng_i = np.random.RandomState(SEED + 1)
for _ in range(N_BOOT):
    ii = np.concatenate([art_idx[a_] for a_ in rng.choice(art, len(art), replace=True)])
    f_ = {n: f1_score(yte[ii], tuned_pred[n][ii], average='macro') for n in NAMES}
    for n in NAMES: ci_g[n].append(f_[n])
    for p in dpairs: d_grp[p].append(f_[p[0]] - f_[p[1]])
    jj = rng_i.randint(0, len(yte), len(yte))
    for p in dpairs: d_ind[p].append(f1_score(yte[jj], tuned_pred[p[0]][jj], average='macro') - f1_score(yte[jj], tuned_pred[p[1]][jj], average='macro'))
pct = lambda v: [round(float(np.percentile(v,2.5)),4), round(float(np.percentile(v,97.5)),4)]
S['bootstrap_ci_f1macro_group'] = {n: pct(ci_g[n]) for n in NAMES}
S['f1macro_diff'] = {f'{a_}-{b_}': {'diff': round(res_tuned[a_]['F1_macro']-res_tuned[b_]['F1_macro'],4), 'ci95_individual': pct(d_ind[(a_,b_)]),
                     'ci95_group': pct(d_grp[(a_,b_)])} for a_, b_ in dpairs}
print('CI bootstrap per artis:', S['bootstrap_ci_f1macro_group']); print('Selisih F1-macro:', S['f1macro_diff'])

# ═══ CELL 10 │ LEARNING CURVE (MODEL TUNED) ══════════════════════════════
from sklearn.base import clone
lc, LCDATA = {}, {}
for n in NAMES:
    ts, trs, vs = learning_curve(clone(tuned[n]), Xtr, ytr, cv=cv_splitter(), groups=gtr if GROUP_SPLIT else None,
                                 scoring='f1_macro', train_sizes=np.linspace(.2,1,4 if QUICK else 6), n_jobs=-1)
    tm, vm = trs.mean(1), vs.mean(1); LCDATA[n] = (ts, tm, vm)
    lc[n] = {'train':round(tm[-1],4),'val':round(vm[-1],4),'gap':round(tm[-1]-vm[-1],4)}
    print(f'{n}: latih={tm[-1]:.4f} validasi={vm[-1]:.4f} gap={tm[-1]-vm[-1]:.4f}')
print('CATATAN: KNN weights=distance membuat skor latih ~1.0 (tiap titik latih = tetangga dirinya sendiri) — gap KNN bukan murni overfitting.')
S['learning_curve'] = lc

# ═══ CELL 11 │ FEATURE IMPORTANCE (MDI + PERMUTATION, RF TUNED) ══════════
rf = tuned['RF'].named_steps['clf']; FEAT_RF = S['features_selected_tuned']['RF']
mdi = pd.Series(rf.feature_importances_, index=FEAT_RF).sort_values(ascending=False)
pi = permutation_importance(tuned['RF'], Xte, yte, n_repeats=PERM_REPEATS, random_state=SEED, scoring='f1_macro', n_jobs=-1)
perm = pd.Series(pi.importances_mean, index=FEATURES).loc[FEAT_RF].sort_values(ascending=False)
imp = pd.DataFrame({'MDI':mdi, 'Permutation':perm}).sort_values('MDI', ascending=False); print(imp.round(4).to_string())
imp.round(4).to_csv('output/tables/tabel_importance.csv'); S['importance'] = imp.round(4).to_dict('index')

# ═══ CELL 12 │ UJI McNEMAR + BONFERRONI ═══════════════════════════════════
def mcnemar(a, b):
    ca, cb = (a == yte), (b == yte); n01 = int((ca & ~cb).sum()); n10 = int((~ca & cb).sum()); k = n01 + n10
    chi2 = (abs(n01-n10)-1)**2/k if k else 0.0
    return n01, n10, chi2, float(stats.chi2.sf(chi2,1)), float(stats.binomtest(min(n01,n10), k, .5).pvalue) if k else 1.0
pairs = [('SVM','RF'),('SVM','KNN'),('RF','KNN')]; alpha = .05/len(pairs); mc = []
for a, b in pairs:
    n01, n10, chi2, p, pe = mcnemar(tuned_pred[a], tuned_pred[b])
    mc.append({'Pasangan':f'{a} vs {b}','A_benar_B_salah':n01,'B_benar_A_salah':n10,'chi2':round(chi2,2),'p':p,'p_exact':pe,
               f'signifikan (α={alpha:.4f})': p < alpha}); 
mc = pd.DataFrame(mc)
mc['odds_ratio_n01_n10'] = (mc.A_benar_B_salah / mc.B_benar_A_salah).round(3)
mc['selisih_akurasi'] = ((mc.A_benar_B_salah - mc.B_benar_A_salah) / len(yte)).round(4)
print(mc.to_string()); mc.to_csv('output/tables/tabel_mcnemar.csv', index=False); S['mcnemar'] = mc.to_dict('records')

# ═══ CELL 13 │ CONFUSION MATRIX, REKOGNISI PER GENRE, JARAK ANTAR GENRE ══
best = max(NAMES, key=lambda n: res_tuned[n]['ROC_AUC_macro_OvR']); S['best_by_auc'] = best
rep_df = pd.DataFrame(classification_report(yte, tuned_pred[best], target_names=CLASSES, output_dict=True)).T.round(3)
print(f'Per-genre ({best} tuned):'); print(rep_df.to_string()); rep_df.to_csv('output/tables/tabel_per_genre.csv')
S['per_genre'] = rep_df.iloc[:len(CLASSES)].to_dict('index')
S['per_genre_4dp'] = pd.DataFrame(classification_report(yte, tuned_pred[best], target_names=CLASSES, output_dict=True)).T.iloc[:len(CLASSES)].round(4).to_dict('index')
cmx = confusion_matrix(yte, tuned_pred[best]); np.fill_diagonal(cmx, 0)
conf = sorted([(CLASSES[i], CLASSES[j], int(cmx[i,j])) for i in range(len(CLASSES)) for j in range(len(CLASSES)) if cmx[i,j]], key=lambda t:-t[2])[:8]
print('Kesalahan terbesar (benar → prediksi, jumlah):', conf); S['top_confusions'] = conf
cm_full = confusion_matrix(yte, tuned_pred[best])
S['predicted_count_per_genre'] = {CLASSES[j]: int(cm_full[:, j].sum()) for j in range(len(CLASSES))}
S['correct_count_per_genre'] = {CLASSES[j]: int(cm_full[j, j]) for j in range(len(CLASSES))}
print('Jumlah prediksi per genre:', S['predicted_count_per_genre'])
mu = df_sel.groupby('track_genre')[FEATURES].mean(); z = (mu - mu.mean())/mu.std()
dd = pd.DataFrame(np.linalg.norm(z.values[:,None]-z.values[None],axis=2), index=mu.index, columns=mu.index).round(3)
if 'acoustic' in dd.index and 'bluegrass' in dd.index: print('Jarak z-score acoustic-bluegrass:', dd.loc['acoustic','bluegrass'])
dd.to_csv('output/tables/tabel_jarak_genre.csv')

# ═══ CELL 14 │ SIMPAN RINGKASAN ANGKA UNTUK ARTIKEL ═════════════════════
def clean(o):
    if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o
json.dump(clean(S), open('output/tables/paper_numbers.json','w'), indent=1, ensure_ascii=False)
print('Tersimpan: output/tables/paper_numbers.json  (gunakan file ini untuk mengisi angka artikel)')
shutil.rmtree(CACHE_DIR, ignore_errors=True)

# ═══ CELL 15 │ FIGUR UNTUK TEMPLATE RABIT (1 file per gambar) ═══════════
import matplotlib as mpl
from matplotlib.ticker import FuncFormatter
CM_ = 1/2.54
W1, W2 = 7.8*CM_, 16.0*CM_            # lebar 1 kolom dan 2 kolom
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','Helvetica','DejaVu Sans'],
    'font.size':8.5,'axes.labelsize':8.5,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
    'axes.linewidth':.8,'xtick.major.width':.8,'ytick.major.width':.8,'figure.dpi':110,'savefig.dpi':600,
    'savefig.bbox':'standard','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
FIGDIR = 'output/figures_rabit'; os.makedirs(FIGDIR, exist_ok=True)
dec = FuncFormatter(lambda v, _: f'{v:.2f}'.replace('.', ','))
thou = FuncFormatter(lambda v, _: f'{int(round(v)):,}'.replace(',', '.'))
def cfmt(v, d=2): return f'{v:.{d}f}'.replace('.', ',')
def newfig(w, h): return plt.figure(figsize=(w, h), constrained_layout=True)
def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(f'{FIGDIR}/{name}.{ext}')
    plt.show(); plt.close(fig)
COL = {'SVM':'#2F5DA8', 'RF':'#2E7D4F', 'KNN':'#C46A1A'}

# A. Distribusi genre (1 kolom)
fig = newfig(W1, 7.2*CM_*1.0); ax = fig.add_subplot(111)
d_ = dist.sort_values(); ax.barh(d_.index, d_.values, color='#2F5DA8', height=.7)
for i, v in enumerate(d_.values): ax.text(v - d_.max()*.02, i, thou(v, 0), ha='right', va='center', color='white', fontsize=7.5, fontweight='bold')
ax.xaxis.set_major_formatter(thou); ax.set_xlabel('Jumlah lagu'); save(fig, 'Gambar_A_distribusi_genre')

# B. Korelasi Pearson (2 kolom)
fig = newfig(W2, 7.2); ax = fig.add_subplot(111)
msk = np.triu(np.ones_like(corr, bool)); ann = np.vectorize(lambda v: cfmt(v, 2))(corr.values)
sns.heatmap(corr, mask=msk, annot=ann, fmt='', cmap='RdBu_r', center=0, vmin=-1, vmax=1, square=True, linewidths=.5, linecolor='white',
            annot_kws={'size':8}, cbar_kws={'shrink':.75, 'label':'Koefisien korelasi Pearson (r)'}, ax=ax)
ax.tick_params(axis='x', rotation=45, labelsize=8.5); ax.tick_params(axis='y', rotation=0, labelsize=8.5)
ax.collections[0].colorbar.ax.yaxis.set_major_formatter(dec)
for sp in ax.spines.values(): sp.set_visible(False)
save(fig, 'Gambar_B_korelasi')

# C. Boxplot fitur per genre — satu gambar per fitur (1 kolom)
for f in ['acousticness', 'energy', 'valence', 'loudness']:
    order = df_sel.groupby('track_genre')[f].median().sort_values().index.tolist()
    fig = newfig(W1, 7.4*CM_); ax = fig.add_subplot(111)
    sns.boxplot(data=df_sel, x=f, y='track_genre', order=order, orient='h', color='#AED6F1', linewidth=.7, fliersize=1.5, ax=ax)
    ax.set_xlabel(f); ax.set_ylabel(''); 
    if f != 'loudness': ax.xaxis.set_major_formatter(dec)
    save(fig, f'Gambar_C_boxplot_{f}')

# D. Feature importance — dua gambar terpisah (1 kolom)
for nm, ser, col, fn in [('MDI', mdi, '#2F5DA8', 'Gambar_D1_importance_MDI'), ('Permutation', perm, '#C46A1A', 'Gambar_D2_importance_permutation')]:
    fig = newfig(W1, 5.6*CM_); ax = fig.add_subplot(111); s_ = ser.sort_values()
    ax.barh(s_.index, s_.values, color=col, height=.7)
    for i, v in enumerate(s_.values): ax.text(v + s_.max()*.01, i, cfmt(v, 3), va='center', fontsize=7.5)
    ax.set_xlim(0, s_.max()*1.22); ax.xaxis.set_major_formatter(dec)
    ax.set_xlabel('Skor importance (' + nm + ')'); save(fig, fn)

# E. Learning curve — satu gambar per model (1 kolom)
for n in NAMES:
    ts, tm, vm = LCDATA[n]; fig = newfig(W1, 5.8*CM_); ax = fig.add_subplot(111)
    ax.plot(ts, tm, 'o-', color=COL[n], lw=1.3, ms=3.5, label='Latih'); ax.plot(ts, vm, 's--', color='#555555', lw=1.3, ms=3.5, label='Validasi')
    ax.set_xlabel('Jumlah data latih'); ax.set_ylabel('F1-Macro'); ax.xaxis.set_major_formatter(thou); ax.yaxis.set_major_formatter(dec)
    ax.set_ylim(0, 1.05); ax.legend(frameon=False, loc='lower right'); save(fig, f'Gambar_E_learning_curve_{n}')

# F1. Baseline vs Tuned (F1-Weighted) (1 kolom)
fig = newfig(W1, 6.2*CM_); ax = fig.add_subplot(111); xx = np.arange(len(NAMES)); w = .36
b1 = [res_base[n]['F1_weighted'] for n in NAMES]; b2 = [res_tuned[n]['F1_weighted'] for n in NAMES]
r1 = ax.bar(xx - w/2, b1, w, color='#9DB7DD', label='Baseline'); r2 = ax.bar(xx + w/2, b2, w, color='#2F5DA8', label='Tuned')
for r in list(r1) + list(r2): ax.text(r.get_x() + r.get_width()/2, r.get_height() + .01, cfmt(r.get_height(), 3), ha='center', fontsize=7)
ax.set_xticks(xx); ax.set_xticklabels(NAMES); ax.set_ylabel('F1-Weighted'); ax.yaxis.set_major_formatter(dec)
ax.set_ylim(0, max(b1 + b2)*1.2); ax.legend(frameon=False, loc='upper left', ncol=2); save(fig, 'Gambar_F1_baseline_vs_tuned')
# F2. Distribusi F1-Macro validasi silang (1 kolom)
fig = newfig(W1, 6.0*CM_); ax = fig.add_subplot(111)
bp = ax.boxplot([rep[n] for n in NAMES], patch_artist=True, widths=.5, medianprops={'color':'black'}); ax.set_xticklabels(NAMES)   # kompatibel semua versi matplotlib
for p_, n in zip(bp['boxes'], NAMES): p_.set_facecolor(COL[n]); p_.set_alpha(.7)
ax.set_ylabel('F1-Macro (validasi silang)'); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.3f}'.replace('.', ','))); save(fig, 'Gambar_F2_cv_f1macro')

# G. Confusion matrix ternormalisasi — satu gambar per model (2 kolom)
for n in NAMES:
    cm = confusion_matrix(yte, tuned_pred[n], normalize='true'); ann = np.vectorize(lambda v: cfmt(v, 2))(cm)
    fig = newfig(W2, 7.6); ax = fig.add_subplot(111)
    sns.heatmap(cm, annot=ann, fmt='', cmap='Blues', vmin=0, vmax=1, xticklabels=CLASSES, yticklabels=CLASSES, linewidths=.4, linecolor='white',
                annot_kws={'size':8}, cbar_kws={'shrink':.75, 'label':'Proporsi per baris'}, ax=ax)
    ax.set_xlabel('Genre prediksi'); ax.set_ylabel('Genre sebenarnya'); ax.tick_params(axis='x', rotation=45); ax.tick_params(axis='y', rotation=0)
    ax.collections[0].colorbar.ax.yaxis.set_major_formatter(dec)
    for sp in ax.spines.values(): sp.set_visible(False)
    save(fig, f'Gambar_G_confusion_{n}')
print('Selesai. File di', FIGDIR, '->', sorted(os.listdir(FIGDIR))[:6], '...')

# ═══ CELL 16 │ TABEL GAYA RABIT (satu file Word, tiga garis) ═════════════
try:
    import docx
except ImportError:
    import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'python-docx']); import docx
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
TABDIR = 'output/tables_rabit'; os.makedirs(TABDIR, exist_ok=True)

def _border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr(); b = tcPr.find(qn('w:tcBorders'))
    if b is None: b = OxmlElement('w:tcBorders'); tcPr.append(b)
    for edge, val in kw.items():
        e = OxmlElement(f'w:{edge}'); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), str(val)); e.set(qn('w:color'), '000000'); b.append(e)
def _fmt(v, d):
    if isinstance(v, (int, np.integer)): return f'{v:,}'.replace(',', '.')
    if isinstance(v, (float, np.floating)): return f'{v:.{d}f}'.replace('.', ',')
    return str(v)
def add_table(doc, caption, df, d=4, index=True, widths=None, size=9):
    p = doc.add_paragraph(); r = p.add_run(caption); r.bold = True; r.font.size = Pt(10); r.font.name = 'Times New Roman'
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
    t = df.reset_index() if index else df
    tb = doc.add_table(rows=1 + len(t), cols=len(t.columns)); tb.autofit = False
    for j, c in enumerate(t.columns):
        cell = tb.rows[0].cells[j]; cell.text = ''; run = cell.paragraphs[0].add_run(str(c)); run.bold = True
        run.font.size = Pt(size); run.font.name = 'Times New Roman'; cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _border(cell, top=12, bottom=6)
    for i in range(len(t)):
        for j, c in enumerate(t.columns):
            cell = tb.rows[i+1].cells[j]; cell.text = ''; run = cell.paragraphs[0].add_run(_fmt(t.iloc[i, j], d))
            run.font.size = Pt(size); run.font.name = 'Times New Roman'
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            if i == len(t) - 1: _border(cell, bottom=12)
    if widths:
        for row in tb.rows:
            for j, wd in enumerate(widths): row.cells[j].width = Cm(wd)
    doc.add_paragraph()

doc = Document(); st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(10)
t1 = pd.DataFrame({'Algoritma':NAMES, 'Parameter':[', '.join(k.replace('clf__','') for k in GRID[n]) for n in NAMES],
                   'Nilai grid':['; '.join(k.replace('clf__','') + ': ' + '/'.join(str(x) for x in v) for k, v in GRID[n].items()) for n in NAMES]})
add_table(doc, 'Tabel 1. Konfigurasi Ruang Parameter Grid Search', t1, index=False, widths=[2.2, 5.3, 8.5])
t2 = pd.DataFrame(res_base).T[['Accuracy','F1_weighted','F1_macro','ROC_AUC_macro_OvR']]; t2.columns = ['Accuracy','F1-W','F1-Macro','ROC-AUC']
t2.index = ['Dummy Classifier (Stratified)','SVM (Baseline)','Random Forest (Baseline)','KNN (Baseline)']; t2.index.name = 'Model'
add_table(doc, 'Tabel 2. Evaluasi Kinerja Model Baseline pada Data Uji', t2, widths=[5.2, 2.4, 2.4, 2.4, 2.4], d=4)
t3 = delta[['F1w_awal','F1w_akhir','Δ_F1w','Konfigurasi']].copy(); t3.columns = ['Awal','Akhir','Δ','Konfigurasi Terbaik']
t3.index = ['SVM','Random Forest','KNN']; t3.index.name = 'Model'; add_table(doc, 'Tabel 3. Dampak Optimasi Hyperparameter terhadap F1-Weighted', t3, widths=[2.6, 1.8, 1.8, 1.8, 8.0], d=4, size=8.5)
t4 = pd.DataFrame(res_tuned).T[['Accuracy','F1_weighted','F1_macro','ROC_AUC_macro_OvR']]; t4.columns = ['Accuracy','F1-W','F1-Macro','ROC-AUC']
t4.index = ['SVM (Tuned)','Random Forest (Tuned)','KNN (Tuned)']; t4.index.name = 'Model'; add_table(doc, 'Tabel 4. Evaluasi Kinerja Model Tuned pada Data Uji', t4, widths=[5.2, 2.4, 2.4, 2.4, 2.4])
t5 = rep_df.iloc[:len(CLASSES)][['precision','recall','f1-score','support']].copy(); t5.columns = ['Precision','Recall','F1-Score','Support']; t5['Support'] = t5['Support'].astype(int); t5.index.name = 'Genre'
add_table(doc, f'Tabel 5. Kinerja per Genre — {best} (Tuned)', t5, widths=[4.0, 2.6, 2.6, 2.6, 2.6], d=3)
t6 = mc.rename(columns={'A_benar_B_salah':'n01','B_benar_A_salah':'n10'}).copy(); t6 = t6[['Pasangan','n01','n10','chi2','p']]; t6['p'] = t6['p'].apply(lambda v: '< 0,001' if v < .001 else cfmt(v, 3))
add_table(doc, 'Tabel 6. Hasil Uji McNemar dengan Koreksi Bonferroni (α = 0,0167)', t6, index=False, widths=[4.0, 2.4, 2.4, 2.4, 2.4], d=2)
t7 = imp.copy(); t7.columns = ['MDI','Permutation']; t7.index.name = 'Fitur'; add_table(doc, 'Tabel 7. Feature Importance Random Forest (Tuned)', t7, widths=[4.5, 3.0, 3.0], d=4)
t8 = out_df[['N Outlier','Pct %']].copy(); t8.columns = ['Jumlah outlier','Persentase (%)']; t8.index.name = 'Fitur'; add_table(doc, 'Tabel 8. Hasil Deteksi Outlier (IQR 1,5×)', t8, widths=[4.5, 3.5, 3.5], d=2)
doc.save(f'{TABDIR}/Tabel_RABIT.docx'); print('Tersimpan:', f'{TABDIR}/Tabel_RABIT.docx')
