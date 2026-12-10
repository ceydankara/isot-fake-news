"""Logistic Regression ile sahte haber tespiti (Özlem'in bölümü).

BU DOSYA NE YAPIYOR?
Bir haber metnini okuyup "SAHTE (1)" mi "GERÇEK (0)" mi diye tahmin eden bir model eğitir.
Ceren'in Naive Bayes dosyasıyla (nb_model.py) AYNI veri, AYNI bölme, AYNI TF-IDF ayarı
kullanılır; böylece iki modeli adil biçimde karşılaştırabiliriz.

ÇALIŞMA SIRASI
  1) Hazır veriyi oku  (eğitim / doğrulama / test olarak %70 / %15 / %15 bölünmüş)
  2) Metinleri sayılara çevir  (TF-IDF)
  3) Farklı ayarları (C, class_weight, ngram, min_df) DOĞRULAMA kümesinde dene, en iyisini seç
  4) Seçilen modeli TEST kümesinde bir kez ölç
  5) Sonuçları ve yorum dosyalarını artifacts_lr/ klasörüne kaydet

KULLANIM
  python lr_model.py                                      # splits/ klasörü varsa onu kullanır
  python lr_model.py --processed handoff/isot_processed.csv   # yoksa bu dosyadan bölmeyi üretir
"""

import argparse      
import ast          
import itertools    
import json         
import time         
from pathlib import Path  

import joblib       
import numpy as np   
import pandas as pd  
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.linear_model import LogisticRegression         
from sklearn.metrics import confusion_matrix, roc_auc_score  

from nb_model import FIXED_TFIDF, MIN_DFS, NGRAMS, RANDOM_STATE, load_splits, metrics


CS = [1, 10, 30, 100, 300, 1000]

# class_weight: sınıflar arasında dikkat dağılımı.
#   None       -> gerçek ve sahte haberlere aynı önemi ver
#   "balanced" -> az olan sınıfa (sahte) biraz daha fazla önem ver
CLASS_WEIGHTS = [None, "balanced"]

HIZLI_AYARLAR = {"clean": [((1, 2), 1)], "raw": [((1, 1), 3)]}


def make_lr(C, class_weight=None):
    """Verilen C ve class_weight değeriyle boş bir Logistic Regression modeli kurar."""
    return LogisticRegression(
        C=C,
        class_weight=class_weight,
        solver="liblinear",        # küçük/orta veride hızlı ve kararlı bir çözücü
        max_iter=2000,             # öğrenirken en fazla kaç tur denesin
        random_state=RANDOM_STATE, # her çalıştırmada aynı sonucu versin
    )


def run_version(version, tr, va, te, out, hizli=False):
    """Bir metin sürümü için (clean ya da raw) bütün işi yapar.

    version : "clean" = kaynak izleri silinmiş metin (asıl sonucumuz)
              "raw"   = ham metin (sadece 'sızıntı' karşılaştırması için)
    tr, va, te : eğitim, doğrulama, test tabloları
    out    : çıktıların yazılacağı klasör
    """
    col = f"text_{version}"  # hangi sütundaki metni kullanacağız
    # y = doğru cevaplar (etiketler): 0 = gerçek, 1 = sahte
    y_tr, y_va, y_te = tr["label"].values, va["label"].values, te["label"].values

    
    ikililer = HIZLI_AYARLAR[version] if hizli else list(itertools.product(NGRAMS, MIN_DFS))
    hazir_matrisler = {}
    for ng, md in ikililer:
        vec = TfidfVectorizer(ngram_range=ng, min_df=md, **FIXED_TFIDF)
        X_tr = vec.fit_transform(tr[col])  # kelime puanlarını SADECE eğitimden öğren
        X_va = vec.transform(va[col])      # doğrulamaya sadece uygula (öğrenme yok!)
        hazir_matrisler[(ng, md)] = (X_tr, X_va, len(vec.vocabulary_))

    # Şimdi her ayar kombinasyonu için modeli eğitip doğrulamada puanlıyoruz.
    sonuc_satirlari = []
    for (ng, md), c, cw in itertools.product(ikililer, CS, CLASS_WEIGHTS):
        X_tr, X_va, kelime_sayisi = hazir_matrisler[(ng, md)]
        model = make_lr(c, cw).fit(X_tr, y_tr)   # eğitim kümesinde öğren
        tahmin = model.predict(X_va)             # doğrulama kümesini tahmin et
        sonuc_satirlari.append(
            {"C": c, "class_weight": str(cw), "ngram": str(ng), "min_df": md,
             "vocab": kelime_sayisi, **metrics(y_va, tahmin)}
        )

    # Sonuçları en iyi F1 (sahte sınıf) en üstte olacak şekilde sıralıyoruz.
    grid = (pd.DataFrame(sonuc_satirlari)
            .sort_values(["f1_fake", "macro_f1"], ascending=False)
            .reset_index(drop=True))
    grid.to_csv(out / f"lr_grid_{version}.csv", index=False)  # tablo olarak da kaydet

    en_iyi = grid.iloc[0]                         # en üstteki satır = en iyi ayar
    en_iyi_ngram = ast.literal_eval(en_iyi["ngram"])  # "(1, 2)" yazısını gerçek (1, 2) yap
    # CSV'de class_weight yazı olarak durur ("None" ya da "balanced"); gerçek değere çeviriyoruz.
    en_iyi_cw = None if en_iyi["class_weight"] == "None" else en_iyi["class_weight"]
    params = {"C": float(en_iyi["C"]),
              "class_weight": en_iyi_cw,
              "ngram_range": list(en_iyi_ngram),
              "min_df": int(en_iyi["min_df"])}

    vec = TfidfVectorizer(ngram_range=en_iyi_ngram, min_df=params["min_df"], **FIXED_TFIDF)
    X_tr = vec.fit_transform(tr[col])
    model = make_lr(params["C"], params["class_weight"]).fit(X_tr, y_tr)

    X_va, X_te = vec.transform(va[col]), vec.transform(te[col])
    tahmin_va, tahmin_te = model.predict(X_va), model.predict(X_te)

    test_olcumleri = metrics(y_te, tahmin_te)  # accuracy, precision, recall, F1, macro-F1
    # ROC-AUC: modelin sahteyi gerçekten ne kadar iyi "sıraladığını" gösterir (1.0 = mükemmel)
    test_olcumleri["roc_auc"] = float(roc_auc_score(y_te, model.decision_function(X_te)))

    res = {
        "model": "LogisticRegression",
        "version": version,
        "params": params,
        "val": metrics(y_va, tahmin_va),
        "test": test_olcumleri,
        # Karışıklık matrisi: [[doğru gerçek, yanlış sahte], [yanlış gerçek, doğru sahte]]
        "confusion_matrix_test": confusion_matrix(y_te, tahmin_te).tolist(),
    }

    # Eğitilmiş TF-IDF'i ve modeli kaydet (sonra tekrar eğitmeden kullanabilmek için)
    joblib.dump(vec, out / f"lr_tfidf_{version}.joblib")
    joblib.dump(model, out / f"lr_model_{version}.joblib")

    # Her kelimenin bir "katsayısı" (ağırlığı) var:
    #   pozitif -> o kelime haberi SAHTEye doğru iter
    #   negatif -> o kelime haberi GERÇEĞE doğru iter
    kelimeler = np.array(vec.get_feature_names_out())
    katsayilar = model.coef_[0]
    pd.DataFrame({
        "sahte_yonunde": kelimeler[np.argsort(-katsayilar)[:30]],   # en pozitif 30 kelime
        "gercek_yonunde": kelimeler[np.argsort(katsayilar)[:30]],   # en negatif 30 kelime
    }).to_csv(out / f"lr_top_terms_{version}.csv", index=False)

    yanlis_mi = tahmin_te != y_te                       # True = yanlış tahmin
    yanlislar = te.loc[yanlis_mi, ["id", "title", "label"]].copy()
    yanlislar["tahmin"] = tahmin_te[yanlis_mi]
    yanlislar.to_csv(out / f"lr_test_errors_{version}.csv", index=False)

    return res, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--processed", default="handoff/isot_processed.csv")
    ap.add_argument("--out", default="artifacts_lr")
    ap.add_argument("--hizli", action="store_true",
                    help="ngram ve min_df sabit, sadece C ve class_weight denenir (kısa sürer)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)  # çıktı klasörü yoksa oluştur

    # Veriyi oku: eğitim (tr), doğrulama (va), test (te)
    tr, va, te = load_splits(args.splits, args.processed)
    print(f"train {len(tr)}, val {len(va)}, test {len(te)}")

    tum_sonuclar = []
    # İki sürümü sırayla çalıştır: önce temiz metin (asıl sonuç), sonra ham metin
    for version in ["clean", "raw"]:
        baslangic = time.time()
        res, grid = run_version(version, tr, va, te, out, hizli=args.hizli)
        tum_sonuclar.append(res)

        print(f"\n== {version} ({time.time() - baslangic:.0f} sn) ==")
        print("Doğrulamada en iyi 5 ayar:\n", grid.head(5).round(4).to_string(index=False))
        print("Seçilen ayar:", res["params"])
        print("VAL :", {k: round(v, 4) for k, v in res["val"].items()})
        print("TEST:", {k: round(v, 4) for k, v in res["test"].items()})
        print("Karışıklık matrisi [[TN,FP],[FN,TP]]:", res["confusion_matrix_test"])

    # Bütün sonuçları tek bir .json dosyasına yaz
    with open(out / "lr_results.json", "w", encoding="utf-8") as f:
        json.dump(tum_sonuclar, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
