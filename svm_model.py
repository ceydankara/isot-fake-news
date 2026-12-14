"""Linear SVM ile sahte haber tespiti (Sema'nın bölümü, Üye 6).

BU DOSYA NE YAPIYOR?
Bir haber metnini okuyup "SAHTE (1)" mi "GERÇEK (0)" mi diye tahmin eden doğrusal bir
Destek Vektör Makinesi (LinearSVC) eğitir. Ceren'in Naive Bayes (nb_model.py) ve Özlem'in
Logistic Regression (lr_model.py) dosyalarıyla AYNI veri, AYNI %70/15/15 bölme, AYNI sabit
TF-IDF ayarları ve AYNI metrik fonksiyonu kullanılır; böylece üç model adil biçimde
karşılaştırılabilir.

ÇALIŞMA SIRASI
  1) Hazır veriyi oku (splits/ klasörü ya da handoff/isot_processed.csv)
  2) Metinleri sayılara çevir (TF-IDF, SADECE eğitim kümesinde fit edilir)
  3) C, ngram_range ve min_df ayarlarını DOĞRULAMA kümesinde dene, en iyisini seç
     (ölçüt: sahte sınıfı F1, eşitlikte macro-F1)
  4) Seçilen modeli TEST kümesinde bir kez ölç
  5) Kaynak bağımlılığı testi: test kümesindeki sahte haberlerin başına
     "WASHINGTON (Reuters) - " eklenince model onları hâlâ sahte buluyor mu?
  6) Sonuçları ve yorum dosyalarını artifacts_svm/ klasörüne kaydet

C NEDİR?
SVM iki sınıfı ayıran bir çizgi (yüksek boyutta bir düzlem) arar. C, eğitimdeki hatalara ne
kadar ceza verileceğini belirler:
  küçük C -> daha "yumuşak" sınır, birkaç eğitim hatasına göz yumar (genelleme için iyi olabilir)
  büyük C -> eğitimdeki her örneği doğru ayırmaya çalışır (ezberleme riski artar)

KULLANIM
  python svm_model.py                                         # splits/ klasörü varsa onu kullanır
  python svm_model.py --processed handoff/isot_processed.csv  # yoksa bu dosyadan bölmeyi üretir
  python svm_model.py --hizli                                 # ngram/min_df sabit, sadece C denenir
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
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.svm import LinearSVC

# Ortak parçalar Ceren'in dosyasından alınır (aynı TF-IDF ayarları, aynı bölme, aynı metrikler)
from nb_model import FIXED_TFIDF, MIN_DFS, NGRAMS, RANDOM_STATE, load_splits, metrics

# Denenecek C değerleri (logaritmik aralık). LinearSVC için tipik iyi değerler 0,1–10 arasındadır;
# aralığın iki ucu da denenir ki seçilen değer aralığın kenarına yapışırsa fark edilsin.
CS = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]

# --hizli modunda kullanılan sabit (ngram, min_df) ikilisi: ön işleme notebook'undaki ayar
HIZLI_AYARLAR = [((1, 2), 3)]

# Kaynak bağımlılığı testinde sahte haberlerin başına eklenen Reuters imzası
REUTERS_IMZASI = "WASHINGTON (Reuters) - "


def make_svm(C):
    """Verilen C değeriyle boş bir LinearSVC modeli kurar."""
    return LinearSVC(
        C=C,
        loss="squared_hinge",       # scikit-learn varsayılanı
        dual="auto",                # veri boyutuna göre hızlı olan çözüm yolunu seçer
        max_iter=10_000,            # büyük C değerlerinde yakınsama için yeterli tur
        random_state=RANDOM_STATE,  # her çalıştırmada aynı sonuç
    )


def kaynak_bagimliligi_testi(model, vec, te, col):
    """Test kümesindeki sahte haberlerin başına Reuters imzası ekleyip tahmini yeniden ölçer.

    Bu metin kasıtlı olarak temizlenmeden modele verilir: amaç, modelin 'Reuters' görünce
    kararını değiştirip değiştirmediğini görmektir (README Bölüm 7'deki testin aynısı).
    """
    sahte = te[te["label"] == 1]
    once = model.predict(vec.transform(sahte[col]))
    sonra = model.predict(vec.transform(REUTERS_IMZASI + sahte[col]))
    return {
        "sahte_haber_sayisi": int(len(sahte)),
        "sahte_bulma_orani_once": float(once.mean()),
        "sahte_bulma_orani_imzali": float(sonra.mean()),
        "karari_degisen_haber": int((once != sonra).sum()),
    }


def run_version(version, tr, va, te, out, hizli=False):
    """Bir metin sürümü için (clean ya da raw) bütün işi yapar.

    version: "clean" = kaynak izleri silinmiş metin (asıl sonuç)
             "raw"   = ham metin (yalnızca sızıntı karşılaştırması için)
    """
    col = f"text_{version}"
    y_tr, y_va, y_te = tr["label"].values, va["label"].values, te["label"].values

    # --- 1) TF-IDF matrislerini bir kez hazırla (C değişince yeniden fit gerekmez) ---
    ikililer = HIZLI_AYARLAR if hizli else list(itertools.product(NGRAMS, MIN_DFS))
    hazir_matrisler = {}
    for ng, md in ikililer:
        vec = TfidfVectorizer(ngram_range=ng, min_df=md, **FIXED_TFIDF)
        X_tr = vec.fit_transform(tr[col])  # sözlük ve IDF SADECE eğitimden öğrenilir
        X_va = vec.transform(va[col])      # doğrulamaya yalnızca uygulanır
        hazir_matrisler[(ng, md)] = (X_tr, X_va, len(vec.vocabulary_))

    # --- 2) Doğrulama kümesinde ızgara arama ---
    satirlar = []
    for (ng, md), c in itertools.product(ikililer, CS):
        X_tr, X_va, kelime_sayisi = hazir_matrisler[(ng, md)]
        t0 = time.time()
        model = make_svm(c).fit(X_tr, y_tr)
        egitim_sn = time.time() - t0
        tahmin = model.predict(X_va)
        satirlar.append({"C": c, "ngram": str(ng), "min_df": md, "vocab": kelime_sayisi,
                         "fit_sn": round(egitim_sn, 2), **metrics(y_va, tahmin)})

    # En iyi F1 (sahte) en üstte; eşitlikte macro-F1, o da eşitse daha küçük C (daha basit model)
    grid = (pd.DataFrame(satirlar)
            .sort_values(["f1_fake", "macro_f1", "C"], ascending=[False, False, True])
            .reset_index(drop=True))
    grid.to_csv(out / f"svm_grid_{version}.csv", index=False)

    en_iyi = grid.iloc[0]
    en_iyi_ngram = ast.literal_eval(en_iyi["ngram"])
    params = {"C": float(en_iyi["C"]), "ngram_range": list(en_iyi_ngram),
              "min_df": int(en_iyi["min_df"])}
    c_kenarda = params["C"] in (min(CS), max(CS))

    # --- 3) Seçilen ayarla modeli kur, teste TEK kez bak ---
    vec = TfidfVectorizer(ngram_range=en_iyi_ngram, min_df=params["min_df"], **FIXED_TFIDF)
    X_tr = vec.fit_transform(tr[col])
    t0 = time.time()
    model = make_svm(params["C"]).fit(X_tr, y_tr)
    egitim_sn = time.time() - t0

    X_va, X_te = vec.transform(va[col]), vec.transform(te[col])
    tahmin_va, tahmin_te = model.predict(X_va), model.predict(X_te)

    test_olcumleri = metrics(y_te, tahmin_te)
    # ROC-AUC: SVM olasılık vermez ama karar değeri (decision_function) sıralama için yeterlidir
    test_olcumleri["roc_auc"] = float(roc_auc_score(y_te, model.decision_function(X_te)))

    res = {
        "model": "LinearSVC",
        "version": version,
        "params": params,
        "c_grid_kenarinda": c_kenarda,
        "egitim_suresi_sn": round(egitim_sn, 2),
        "val": metrics(y_va, tahmin_va),
        "test": test_olcumleri,
        "confusion_matrix_test": confusion_matrix(y_te, tahmin_te).tolist(),  # [[TN, FP], [FN, TP]]
        "kaynak_bagimliligi_testi": kaynak_bagimliligi_testi(model, vec, te, col),
    }

    joblib.dump(vec, out / f"svm_tfidf_{version}.joblib")
    joblib.dump(model, out / f"svm_model_{version}.joblib")

    # --- 4) Yorum için: en etkili kelimeler (katsayı > 0 sahte, < 0 gerçek yönünde) ---
    kelimeler = np.array(vec.get_feature_names_out())
    katsayilar = model.coef_[0]
    pd.DataFrame({
        "sahte_yonunde": kelimeler[np.argsort(-katsayilar)[:30]],
        "sahte_katsayi": np.round(np.sort(katsayilar)[::-1][:30], 4),
        "gercek_yonunde": kelimeler[np.argsort(katsayilar)[:30]],
        "gercek_katsayi": np.round(np.sort(katsayilar)[:30], 4),
    }).to_csv(out / f"svm_top_terms_{version}.csv", index=False)

    # --- 5) Yanlış tahmin edilen test haberleri (Süheyla'nın hata analizi için) ---
    skor = model.decision_function(X_te)
    yanlis = tahmin_te != y_te
    yanlislar = te.loc[yanlis, ["id", "title", "label"]].copy()
    yanlislar["tahmin"] = tahmin_te[yanlis]
    yanlislar["skor"] = np.round(skor[yanlis], 4)  # sıfırdan uzaklık = modelin ne kadar emin olduğu
    yanlislar.to_csv(out / f"svm_test_errors_{version}.csv", index=False)

    return res, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--processed", default="handoff/isot_processed.csv")
    ap.add_argument("--out", default="artifacts_svm")
    ap.add_argument("--hizli", action="store_true",
                    help="ngram ve min_df sabit, sadece C denenir (kısa sürer)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(exist_ok=True)

    tr, va, te = load_splits(args.splits, args.processed)
    print(f"train {len(tr)}, val {len(va)}, test {len(te)}")

    tum_sonuclar = []
    for version in ["clean", "raw"]:  # clean = asıl sonuç, raw = sızıntı karşılaştırması
        baslangic = time.time()
        res, grid = run_version(version, tr, va, te, out, hizli=args.hizli)
        tum_sonuclar.append(res)

        print(f"\n== {version} ({time.time() - baslangic:.0f} sn) ==")
        print("Doğrulamada en iyi 5 ayar:\n", grid.head(5).round(4).to_string(index=False))
        print("Seçilen ayar:", res["params"])
        if res["c_grid_kenarinda"]:
            print("UYARI: seçilen C denenen aralığın kenarında; aralık genişletilmeli.")
        print("VAL :", {k: round(v, 4) for k, v in res["val"].items()})
        print("TEST:", {k: round(v, 4) for k, v in res["test"].items()})
        print("Karışıklık matrisi [[TN,FP],[FN,TP]]:", res["confusion_matrix_test"])
        print("Kaynak bağımlılığı testi:", res["kaynak_bagimliligi_testi"])

    with open(out / "svm_results.json", "w", encoding="utf-8") as f:
        json.dump(tum_sonuclar, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
