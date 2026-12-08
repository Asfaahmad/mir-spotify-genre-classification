# -*- coding: utf-8 -*-
"""Seleksi fitur majority voting sebagai transformer scikit-learn (v1.3).

Pada v1.2 seleksi fitur dijalankan sekali pada seluruh data latih sebelum GridSearchCV, sehingga fold validasi
di dalam GridSearchCV ikut memengaruhi fitur yang dipilih. Mulai v1.3 seleksi fitur diletakkan di dalam Pipeline,
sehingga di-fit ulang pada setiap fold validasi silang, learning curve, dan uji ketahanan, hanya dari data latih fold itu.

Aturan sama dengan v1.0-v1.2: VarianceThreshold(0,001) + SelectKBest(ANOVA F, k=7) + RFE(Random Forest 100 pohon, 7 fitur);
fitur dipertahankan bila mendapat minimal 2 dari 3 suara.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, RFE
from sklearn.ensemble import RandomForestClassifier


class VotingSelector(BaseEstimator, TransformerMixin):
    def __init__(self, k=7, var_threshold=0.001, rfe_estimators=100, min_votes=2, random_state=42):
        self.k = k
        self.var_threshold = var_threshold
        self.rfe_estimators = rfe_estimators
        self.min_votes = min_votes
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        k = min(self.k, X.shape[1])
        self.vt_ = VarianceThreshold(self.var_threshold).fit(X).get_support().astype(int)
        skb = SelectKBest(f_classif, k=k).fit(X, y)
        self.skb_ = skb.get_support().astype(int)
        self.anova_F_, self.anova_p_ = skb.scores_, skb.pvalues_
        rf = RandomForestClassifier(n_estimators=self.rfe_estimators, random_state=self.random_state, n_jobs=1)
        self.rfe_ = RFE(rf, n_features_to_select=k, step=1).fit(X, y).get_support().astype(int)
        self.votes_ = self.vt_ + self.skb_ + self.rfe_
        self.support_ = self.votes_ >= self.min_votes
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.support_]

    def get_support(self):
        return self.support_
