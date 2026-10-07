#!/usr/bin/env python3
"""
Eksperimen kebocoran antar-artis (artist leakage).

Membandingkan dua skema pembagian data dengan HYPERPARAMETER DEFAULT (baseline):
  * GROUP  : pembagian stratified per artis (tidak ada artis yang sama di data latih dan uji)  -> skenario utama artikel
  * RANDOM : pembagian stratified biasa (artis yang sama boleh muncul di data latih dan uji)

Percobaan diulang pada beberapa seed agar selisih dapat dibandingkan dengan variasi antar-pembagian.
Praproses identik dengan notebook (pemilihan 10 genre pertama, deduplikasi track_id dan artis+judul,
seleksi fitur majority voting pada data latih, StandardScaler di dalam Pipeline).

Contoh:
    python leakage_experiment.py --data data/spotify_dataset.csv --seeds 42 7 123 2024 99 --out results/leakage
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")
FEATURES = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo"]
MODELS = ["SVM", "RF", "KNN"]


def load_prepare(path):
    df = pd.read_csv(path)
    counts = df.track_genre.value_counts()                                # sama dengan notebook (GENRE_MODE='first10'):
    ranked = counts.rename_axis("genre").reset_index(name="n").sort_values(["n", "genre"], ascending=[False, True])
    top = ranked.genre.head(10).tolist()                                  # urutan deterministik (jumlah menurun, lalu abjad)
    d = df[df.track_genre.isin(top)].drop_duplicates(subset=["track_id"])
    d = d.drop_duplicates(subset=["artists", "track_name"])               # DEDUP_ARTIST_TRACK=True
    return d.dropna(subset=FEATURES).reset_index(drop=True), top


def select_features(Xtr, ytr, seed):
    vt = VarianceThreshold(0.001).fit(Xtr).get_support()
    skb = SelectKBest(f_classif, k=7).fit(Xtr, ytr).get_support()
    rfe = RFE(RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
              n_features_to_select=7, step=1).fit(Xtr, ytr).get_support()
    votes = vt.astype(int) + skb.astype(int) + rfe.astype(int)
    return np.where(votes >= 2)[0]


def make_pipe(name, seed):
    clf = {"SVM": SVC(kernel="rbf", probability=True, random_state=seed),
           "RF": RandomForestClassifier(random_state=seed, n_jobs=-1),
           "KNN": KNeighborsClassifier()}[name]
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])


def split(y, groups, seed, mode):
    if mode == "GROUP":
        return next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)


def run_one(d, seed, mode):
    le = LabelEncoder(); y = le.fit_transform(d.track_genre)
    X = d[FEATURES].values; groups = d.artists.fillna("NA").astype(str).values
    tr, te = split(y, groups, seed, mode)
    seen = set(groups[tr])
    info = dict(n_train=len(tr), n_test=len(te), artists_overlap=len(seen & set(groups[te])),
                test_share_seen_artist=float(np.mean([g in seen for g in groups[te]])))
    idx = select_features(X[tr], y[tr], seed)
    rows = []
    for name in MODELS:
        m = make_pipe(name, seed).fit(X[tr][:, idx], y[tr])
        p = m.predict(X[te][:, idx]); pr = m.predict_proba(X[te][:, idx])
        rows.append(dict(seed=seed, mode=mode, model=name, accuracy=accuracy_score(y[te], p),
                         f1_macro=f1_score(y[te], p, average="macro"), f1_weighted=f1_score(y[te], p, average="weighted"),
                         roc_auc=roc_auc_score(y[te], pr, multi_class="ovr", average="macro"),
                         n_features=len(idx), **info))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.environ.get("MIR_DATA", "data/spotify_dataset.csv"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 123, 2024, 99])
    ap.add_argument("--out", default="results/leakage")
    a = ap.parse_args()
    if not os.path.exists(a.data):
        raise SystemExit(f"Dataset tidak ditemukan: {a.data} (lihat README untuk cara mengunduh)")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    d, top = load_prepare(a.data)
    print(f"Sampel setelah deduplikasi: {len(d):,} | genre: {top}")
    rows = []
    for seed in a.seeds:
        for mode in ("GROUP", "RANDOM"):
            t0 = time.time(); rows += run_one(d, seed, mode)
            print(f"seed={seed:<5} {mode:<6} selesai ({time.time()-t0:.0f} dtk)")
    raw = pd.DataFrame(rows); raw.to_csv(a.out + "_raw.csv", index=False)
    metrics = ["accuracy", "f1_macro", "f1_weighted", "roc_auc"]
    summ = raw.groupby(["model", "mode"])[metrics].agg(["mean", "std"]).round(4)
    summ.to_csv(a.out + "_summary.csv")
    # selisih berpasangan per seed (RANDOM - GROUP)
    piv = raw.pivot_table(index=["model", "seed"], columns="mode", values=metrics)
    diff = pd.DataFrame({m: piv[(m, "RANDOM")] - piv[(m, "GROUP")] for m in metrics})
    cols = {}
    for m in metrics:
        g = diff[m].groupby("model")
        cols[f"{m}_mean"] = g.mean(); cols[f"{m}_std"] = g.std(); cols[f"{m}_n_positif"] = g.apply(lambda x: int((x > 0).sum()))
    dsum = pd.DataFrame(cols).round(4)
    dsum["n_seed"] = len(a.seeds); dsum.to_csv(a.out + "_paired_diff.csv")
    ov = raw.drop_duplicates(["seed", "mode"])[["seed", "mode", "artists_overlap", "test_share_seen_artist", "n_train", "n_test"]]
    ov.to_csv(a.out + "_overlap.csv", index=False)
    print("\nRingkasan (rata-rata ± simpangan baku antar seed):\n", summ.to_string())
    print("\nSelisih RANDOM - GROUP (rata-rata, simpangan baku, jumlah seed dengan selisih > 0):\n", dsum.to_string())
    print("\nArtis yang sama pada data latih dan uji:\n", ov.groupby("mode")[["artists_overlap", "test_share_seen_artist"]].mean().round(3).to_string())
    json.dump({"seeds": a.seeds, "genres": top, "n_samples": len(d)}, open(a.out + "_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
