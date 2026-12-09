"""Multinomial Naive Bayes (komut satırı sürümü; aynı işi ISOT_Naive_Bayes.ipynb yapar).

- Bölme: ISOT_Preprocessing_Error_Analysis.ipynb'in ürettiği splits/train.csv, val.csv, test.csv dosyaları (%70/15/15, random_state=42).
- TF-IDF yalnızca eğitimde fit edilir (Pipeline ile); alpha, ngram_range, min_df doğrulama (val)
  kümesinde seçilir; test kümesine seçim bittikten sonra TEK kez bakılır.
- Ham (text_raw) ve temizlenmiş (text_clean) sürüm ayrı ayrı çalıştırılır.

Kullanım:
    python nb_model.py                      # splits/ klasöründen okur
    python nb_model.py --splits yol/splits  # başka klasör
    python nb_model.py --processed yol/isot_processed.csv  # splits yoksa bölmeyi bundan üretir
Çıktılar artifacts_nb/ klasörüne yazılır.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

RANDOM_STATE = 42  # MultinomialNB deterministiktir; ortak protokol için yine de sabit tutulur
ALPHAS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
NGRAMS = [(1, 1), (1, 2)]
MIN_DFS = [1, 2, 3, 5]
# ISOT_Preprocessing_Error_Analysis.ipynb'deki TF-IDF ayarlarından alpha/ngram/min_df dışındakiler aynı tutulur (adil karşılaştırma)
FIXED_TFIDF = dict(lowercase=True, stop_words="english", max_df=0.9,
                   max_features=100_000, sublinear_tf=True)


def combine_title_text(title, body):
    """ISOT_Preprocessing_Error_Analysis.ipynb'deki başlık + metin birleştirme (birebir aynı)."""
    title, body = str(title).strip(), str(body).strip()
    if not title:
        return body
    if not body:
        return title
    return title + (" " if title[-1] in ".!?" else ". ") + body


def make_split_70_15_15(data, seed=RANDOM_STATE):
    """ISOT_Preprocessing_Error_Analysis.ipynb'deki %70/15/15 stratified bölme (birebir aynı)."""
    idx_trval, idx_test = train_test_split(
        data.index, test_size=0.15, stratify=data["label"], random_state=seed)
    idx_train, idx_val = train_test_split(
        idx_trval, test_size=0.15 / 0.85, stratify=data.loc[idx_trval, "label"], random_state=seed)
    split = pd.Series("train", index=data.index)
    split.loc[idx_val] = "val"
    split.loc[idx_test] = "test"
    return split


def load_splits(splits_dir, processed_csv):
    """splits/*.csv varsa onları okur; yoksa isot_processed.csv'den aynı bölmeyi üretir."""
    splits_dir = Path(splits_dir)
    names = ["train", "val", "test"]
    if all((splits_dir / f"{n}.csv").exists() for n in names):
        return [pd.read_csv(splits_dir / f"{n}.csv", keep_default_na=False) for n in names]
    processed_csv = Path(processed_csv)
    if not processed_csv.exists():
        sys.exit(f"HATA: {splits_dir}/train|val|test.csv de {processed_csv} de bulunamadı. "
                 "Drive klasöründen indirip --splits veya --processed ile yolu verin.")
    print(f"splits/ yok, {processed_csv} dosyasından bölme üretiliyor (ISOT_Preprocessing_Error_Analysis.ipynb ile aynı kod).")
    sys.path.insert(0, str(Path(__file__).parent / "handoff"))
    from source_cleaning import clean_source_cues
    df = pd.read_csv(processed_csv, keep_default_na=False)
    df["title_clean"] = df["title"].map(clean_source_cues)
    df["text_raw"] = [combine_title_text(t, b) for t, b in zip(df["title"], df["raw_text"])]
    df["text_clean"] = [combine_title_text(t, b) for t, b in zip(df["title_clean"], df["clean_text"])]
    df["split"] = make_split_70_15_15(df)
    return [df[df["split"] == n].reset_index(drop=True) for n in names]


def metrics(y_true, y_pred):
    """Pozitif sınıf = Sahte (1). Ortak değerlendirme modülü hazır olunca onunla değiştirilebilir."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_fake": precision_score(y_true, y_pred, zero_division=0),
        "recall_fake": recall_score(y_true, y_pred, zero_division=0),
        "f1_fake": f1_score(y_true, y_pred, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def run_version(version, tr, va, te, out):
    col = f"text_{version}"
    y_tr, y_va, y_te = tr["label"].values, va["label"].values, te["label"].values

    # --- 1) Doğrulama kümesinde ızgara arama ---
    rows = []
    cache = {}  # (ngram, min_df) -> TF-IDF matrisleri; alpha için yeniden fit gerekmez
    for ng, md in itertools.product(NGRAMS, MIN_DFS):
        vec = TfidfVectorizer(ngram_range=ng, min_df=md, **FIXED_TFIDF)
        X_tr = vec.fit_transform(tr[col])          # fit: SADECE eğitim
        X_va = vec.transform(va[col])              # val: sadece transform
        cache[(ng, md)] = (X_tr, X_va, len(vec.vocabulary_))
    for (ng, md), a in itertools.product(itertools.product(NGRAMS, MIN_DFS), ALPHAS):
        X_tr, X_va, vocab = cache[(ng, md)]
        pred = MultinomialNB(alpha=a).fit(X_tr, y_tr).predict(X_va)
        rows.append({"alpha": a, "ngram": str(ng), "min_df": md, "vocab": vocab, **metrics(y_va, pred)})
    grid = pd.DataFrame(rows).sort_values(["f1_fake", "macro_f1"], ascending=False).reset_index(drop=True)
    grid.to_csv(out / f"nb_grid_{version}.csv", index=False)
    best = grid.iloc[0]
    best_ng = eval(best["ngram"])
    params = {"alpha": float(best["alpha"]), "ngram_range": list(best_ng), "min_df": int(best["min_df"])}

    # --- 2) Seçilen parametrelerle modeli kur, test'e TEK kez bak ---
    vec = TfidfVectorizer(ngram_range=best_ng, min_df=params["min_df"], **FIXED_TFIDF)
    X_tr = vec.fit_transform(tr[col])
    clf = MultinomialNB(alpha=params["alpha"]).fit(X_tr, y_tr)
    pred_va, pred_te = clf.predict(vec.transform(va[col])), clf.predict(vec.transform(te[col]))
    res = {"version": version, "params": params,
           "val": metrics(y_va, pred_va), "test": metrics(y_te, pred_te),
           "confusion_matrix_test": confusion_matrix(y_te, pred_te).tolist()}  # [[TN, FP], [FN, TP]]

    joblib.dump(vec, out / f"nb_tfidf_{version}.joblib")
    joblib.dump(clf, out / f"nb_model_{version}.joblib")

    # --- 3) Yorum için: sınıfı en çok belirleyen sözcükler ---
    terms = np.array(vec.get_feature_names_out())
    diff = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]  # >0: sahte, <0: gerçek yönünde
    pd.DataFrame({"sahte_yonunde": terms[np.argsort(-diff)[:30]],
                  "gercek_yonunde": terms[np.argsort(diff)[:30]]}).to_csv(
        out / f"nb_top_terms_{version}.csv", index=False)

    # --- 4) Yanlış sınıflandırılan test örnekleri (hata analizi için) ---
    wrong = te.loc[pred_te != y_te, ["id", "title", "label"]].copy()
    wrong["tahmin"] = pred_te[pred_te != y_te]
    wrong.to_csv(out / f"nb_test_errors_{version}.csv", index=False)
    return res, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--processed", default="handoff/isot_processed.csv")
    ap.add_argument("--out", default="artifacts_nb")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(exist_ok=True)
    tr, va, te = load_splits(args.splits, args.processed)
    print(f"train {len(tr)}, val {len(va)}, test {len(te)}")

    all_res = []
    for version in ["clean", "raw"]:   # clean = asıl sonuç, raw = sızıntı karşılaştırması
        t = time.time()
        res, grid = run_version(version, tr, va, te, out)
        all_res.append(res)
        print(f"\n== {version} ({time.time() - t:.0f} sn) ==")
        print("En iyi 5 (val):\n", grid.head(5).round(4).to_string(index=False))
        print("Seçilen:", res["params"])
        print("VAL :", {k: round(v, 4) for k, v in res["val"].items()})
        print("TEST:", {k: round(v, 4) for k, v in res["test"].items()})
        print("CM test [[TN,FP],[FN,TP]]:", res["confusion_matrix_test"])
    json.dump(all_res, open(out / "nb_results.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()