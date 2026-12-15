"""Baseline 0 (non-LLM): character n-gram TF-IDF retrieval + column re-mapping.

For a test question, find the most similar training question (char 2-4 grams, robust
to Banglish spelling), take its pandas code, and re-map every column name it uses
to a column of the new table chosen by header similarity + dtype match.
Single attempt, no neural model, no repair.
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_numeric_dtype(series):
        return "num"
    s = series.dropna().astype(str).head(20)
    if len(s) and s.str.match(r"^\d{4}-\d{2}-\d{2}").all():
        return "date"
    return "text"


class RetrievalBaseline:
    def __init__(self, train_items):
        self.train = train_items
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True, sublinear_tf=True)
        self.X = self.vec.fit_transform([t["question"] for t in train_items])
        self._cols = {}

    def _table(self, path):
        if path not in self._cols:
            df = pd.read_csv(path)
            self._cols[path] = {c: _kind(df[c]) for c in df.columns}
        return self._cols[path]

    def predict(self, question: str, csv_path: str):
        q = self.vec.transform([question])
        best = int(np.argmax(cosine_similarity(q, self.X)[0]))
        src = self.train[best]
        src_cols = self._table(src["csv"])
        tgt_cols = self._table(csv_path)
        code = src["code"]
        used = [c for c in sorted(src_cols, key=len, reverse=True)
                if re.search(r"""(['"])""" + re.escape(c) + r"""\1""", code)]
        if not used:
            return code, src["id"], {}
        names = list(tgt_cols)
        # header similarity to source column + overlap with the new question
        hv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3)).fit(names + used + [question])
        T = hv.transform(names)
        qsim = cosine_similarity(hv.transform([question]), T)[0]
        mapping, taken = {}, set()
        for c in used:
            sim = cosine_similarity(hv.transform([c]), T)[0] + 0.5 * qsim
            order = [names[j] for j in np.argsort(-sim) if names[j] not in taken]
            same_kind = [n for n in order if tgt_cols[n] == src_cols[c]]
            pick = (same_kind or order or [None])[0]
            if pick is not None:
                mapping[c] = pick
                taken.add(pick)
        for c, new in mapping.items():
            code = re.sub(r"""(['"])""" + re.escape(c) + r"""\1""", lambda m: m.group(1) + new + m.group(1), code)
        return code, src["id"], mapping
