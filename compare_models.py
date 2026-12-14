"""Üç modelin (Naive Bayes, Logistic Regression, Linear SVM) test sonuçlarını birleştirir (Üye 6).

BU DOSYA NE YAPIYOR?
1) artifacts_nb/nb_results.json, artifacts_lr/lr_results.json ve artifacts_svm/svm_results.json
   dosyalarını okur ve tek bir karşılaştırma tablosu üretir (CSV + rapora yapıştırılabilir Markdown).
   Ana karar ölçütü: TEST kümesinde sahte sınıfı F1 (clean sürüm). Bu adım için veri gerekmez.
2) Veri (splits/ veya isot_processed.csv) bulunursa kayıtlı modelleri yükleyip ek olarak:
   - McNemar testi: iki modelin test hataları arasındaki fark tesadüf olabilir mi?
   - Kaynak bağımlılığı testi: sahte haberlerin başına "WASHINGTON (Reuters) - " eklenince
     her model onları hâlâ sahte buluyor mu? (üç model için aynı test)
   Model ve hiperparametre seçimi zaten yapılmış olduğundan bu adım test kümesine yeni bir
   seçim için bakmaz; yalnızca seçilmiş modelleri karşılaştırır.

KULLANIM
  python compare_models.py                                         # tablo (+ veri varsa ek testler)
  python compare_models.py --processed handoff/isot_processed.csv  # splits/ yoksa
  python compare_models.py --sadece-tablo                          # veriyi hiç okuma
Çıktılar comparison/ klasörüne yazılır.
"""

import argparse
import itertools
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

# Farklı scikit-learn sürümünde kaydedilmiş modeller uyarı verir; asıl kontrol aşağıdaki
# karışıklık matrisi karşılaştırmasıdır (tahminler aynıysa sürüm farkı sorun değildir).
warnings.filterwarnings("ignore", message="Trying to unpickle estimator")

MODELLER = [
    # (görünen ad, sonuç dosyası, joblib öneki, sorumlu)
    ("Multinomial Naive Bayes", "artifacts_nb/nb_results.json", "artifacts_nb/nb", "Ceren Mutlu"),
    ("Logistic Regression", "artifacts_lr/lr_results.json", "artifacts_lr/lr", "Özlem Şen"),
    ("Linear SVM", "artifacts_svm/svm_results.json", "artifacts_svm/svm", "Sema Nur Tezcan"),
]
# Her modelin ızgarasında denenen ana parametrenin aralığı (seçilen değer kenarda mı diye bakmak için)
IZGARA = {
    "Multinomial Naive Bayes": ("alpha", [0.001, 1.0]),
    "Logistic Regression": ("C", [1, 1000]),
    "Linear SVM": ("C", [0.01, 30]),
}
REUTERS_IMZASI = "WASHINGTON (Reuters) - "
SURUM_AD = {"clean": "Temiz (kaynak izleri silinmiş)", "raw": "Ham (sızıntılı)"}


def sonuclari_oku():
    satirlar = []
    for ad, dosya, _, sorumlu in MODELLER:
        if not Path(dosya).exists():
            print(f"UYARI: {dosya} yok, {ad} tabloya eklenmedi.")
            continue
        for r in json.load(open(dosya, encoding="utf-8")):
            p = r["params"]
            ana_param, (alt, ust) = IZGARA[ad]
            satirlar.append({
                "Model": ad,
                "Sorumlu": sorumlu,
                "Sürüm": r["version"],
                "Seçilen ayarlar": ", ".join(f"{k}={v}" for k, v in p.items()),
                "Ana parametre kenarda": p[ana_param] in (alt, ust),
                "Val F1 (sahte)": r["val"]["f1_fake"],
                "Accuracy": r["test"]["accuracy"],
                "Precision (sahte)": r["test"]["precision_fake"],
                "Recall (sahte)": r["test"]["recall_fake"],
                "F1 (sahte)": r["test"]["f1_fake"],
                "Macro-F1": r["test"]["macro_f1"],
                "ROC-AUC": r["test"].get("roc_auc", np.nan),
                "TN": r["confusion_matrix_test"][0][0], "FP": r["confusion_matrix_test"][0][1],
                "FN": r["confusion_matrix_test"][1][0], "TP": r["confusion_matrix_test"][1][1],
            })
    tablo = pd.DataFrame(satirlar)
    tablo["Hata sayısı"] = tablo["FP"] + tablo["FN"]
    # Sıralama: önce temiz sürüm, sonra test F1 (sahte) büyükten küçüğe
    tablo["_s"] = tablo["Sürüm"].map({"clean": 0, "raw": 1})
    tablo = tablo.sort_values(["_s", "F1 (sahte)"], ascending=[True, False]).drop(columns="_s")
    tablo.insert(3, "Sıra", tablo.groupby("Sürüm").cumcount() + 1)
    return tablo.reset_index(drop=True)


def tr_sayi(x, basamak=4):
    """0.9849 -> '0,9849' (rapor Türkçe olduğu için ondalık virgül)."""
    if isinstance(x, (float, np.floating)):
        return "–" if np.isnan(x) else f"{x:.{basamak}f}".replace(".", ",")
    return str(x)


def markdown_tablo(tablo):
    parcalar = []
    for surum in ["clean", "raw"]:
        t = tablo[tablo["Sürüm"] == surum]
        if t.empty:
            continue
        en_iyi = t["F1 (sahte)"].max()
        parcalar.append(f"### {SURUM_AD[surum]} metin – test kümesi\n")
        parcalar.append("| Sıra | Model | Accuracy | Precision (sahte) | Recall (sahte) | **F1 (sahte)** "
                        "| Macro-F1 | ROC-AUC | FP | FN | Seçilen ayarlar |")
        parcalar.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for _, r in t.iterrows():
            f1 = tr_sayi(r["F1 (sahte)"])
            f1 = f"**{f1}**" if r["F1 (sahte)"] == en_iyi else f1
            ayar = r["Seçilen ayarlar"] + (" ⚠" if r["Ana parametre kenarda"] else "")
            parcalar.append(
                f"| {r['Sıra']} | {r['Model']} | {tr_sayi(r['Accuracy'])} | {tr_sayi(r['Precision (sahte)'])} "
                f"| {tr_sayi(r['Recall (sahte)'])} | {f1} | {tr_sayi(r['Macro-F1'])} | {tr_sayi(r['ROC-AUC'])} "
                f"| {r['FP']} | {r['FN']} | {ayar} |")
        parcalar.append("")
    parcalar.append("Pozitif sınıf: Sahte (1). FP = sahte sanılan gerçek haber, FN = kaçırılan sahte haber. "
                    "⚠ = seçilen ana parametre denenen aralığın kenarında.\n")

    # Sızıntı etkisi: ham - temiz F1 farkı
    pv = tablo.pivot(index="Model", columns="Sürüm", values="F1 (sahte)")
    if {"clean", "raw"} <= set(pv.columns):
        parcalar.append("### Kaynak sızıntısının etkisi (test F1, sahte sınıfı)\n")
        parcalar.append("| Model | Temiz | Ham | Fark (ham − temiz) |")
        parcalar.append("|---|---|---|---|")
        for m, r in pv.sort_values("clean", ascending=False).iterrows():
            parcalar.append(f"| {m} | {tr_sayi(r['clean'])} | {tr_sayi(r['raw'])} | "
                            f"{tr_sayi(r['raw'] - r['clean'])} |")
        parcalar.append("")
    return "\n".join(parcalar)


def mcnemar(y, p1, p2):
    """Kesin (binom) McNemar testi. b: yalnızca 1. modelin yanıldığı, c: yalnızca 2. modelin yanıldığı."""
    d1, d2 = p1 == y, p2 == y
    b, c = int((~d1 & d2).sum()), int((d1 & ~d2).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


def veri_gerektiren_testler(splits, processed, out):
    from nb_model import load_splits
    _, _, te = load_splits(splits, processed)
    y = te["label"].values
    md = []

    for surum in ["clean", "raw"]:
        col = f"text_{surum}"
        tahminler, kaynak = {}, []
        sahte = te[te["label"] == 1]
        for ad, _, onek, _ in MODELLER:
            mdl, vec = Path(f"{onek}_model_{surum}.joblib"), Path(f"{onek}_tfidf_{surum}.joblib")
            if not (mdl.exists() and vec.exists()):
                continue
            model, vec = joblib.load(mdl), joblib.load(vec)
            tahminler[ad] = model.predict(vec.transform(te[col]))
            once = model.predict(vec.transform(sahte[col]))
            sonra = model.predict(vec.transform(REUTERS_IMZASI + sahte[col]))
            kaynak.append({"Model": ad, "Sürüm": surum,
                           "Sahte bulma oranı (önce)": once.mean(),
                           "Sahte bulma oranı (imza eklenince)": sonra.mean(),
                           "Kararı değişen sahte haber": int((once != sonra).sum())})

        # Güvenlik kontrolü: yeniden üretilen tahminler JSON'daki karışıklık matrisiyle aynı olmalı.
        # Tutmuyorsa bölme ya da kütüphane sürümü farklıdır; o zaman bu testlerin sonucu güvenilmez.
        for ad, dosya, _, _ in MODELLER:
            if ad not in tahminler:
                continue
            kayitli = next(r["confusion_matrix_test"] for r in json.load(open(dosya, encoding="utf-8"))
                           if r["version"] == surum)
            yeni = confusion_matrix(y, tahminler[ad]).tolist()
            durum = "tutuyor" if yeni == kayitli else f"TUTMUYOR (kayıtlı {kayitli}, yeni {yeni})"
            print(f"[kontrol] {ad} / {surum}: karışıklık matrisi {durum}")
            if yeni != kayitli:
                md.append(f"> UYARI: {ad} ({surum}) için yeniden üretilen tahminler kayıtlı sonuçla aynı değil.\n")

        mc = []
        for (a1, p1), (a2, p2) in itertools.combinations(tahminler.items(), 2):
            b, c, p = mcnemar(y, p1, p2)
            mc.append({"Sürüm": surum, "Model 1": a1, "Model 2": a2,
                       "Yalnız Model 1 yanlış": b, "Yalnız Model 2 yanlış": c, "p-değeri": p,
                       "Fark anlamlı mı (p<0,05)": "Evet" if p < 0.05 else "Hayır"})
        mc_df, ky_df = pd.DataFrame(mc), pd.DataFrame(kaynak)
        mc_df.to_csv(out / f"mcnemar_{surum}.csv", index=False)
        ky_df.to_csv(out / f"kaynak_bagimliligi_{surum}.csv", index=False)

        md.append(f"### McNemar testi – {SURUM_AD[surum]} metin\n")
        md.append("| Model 1 | Model 2 | Yalnız Model 1 yanlış | Yalnız Model 2 yanlış | p-değeri | Anlamlı mı? |")
        md.append("|---|---|---|---|---|---|")
        for _, r in mc_df.iterrows():
            md.append(f"| {r['Model 1']} | {r['Model 2']} | {r['Yalnız Model 1 yanlış']} | "
                      f"{r['Yalnız Model 2 yanlış']} | {r['p-değeri']:.2g} | {r['Fark anlamlı mı (p<0,05)']} |")
        md.append("")
        md.append(f"### Kaynak bağımlılığı testi – {SURUM_AD[surum]} metinle eğitilen modeller\n")
        md.append("| Model | Sahte bulma oranı (önce) | İmza eklenince | Kararı değişen |")
        md.append("|---|---|---|---|")
        for _, r in ky_df.iterrows():
            md.append(f"| {r['Model']} | %{tr_sayi(100 * r['Sahte bulma oranı (önce)'], 1)} | "
                      f"%{tr_sayi(100 * r['Sahte bulma oranı (imza eklenince)'], 1)} | "
                      f"{r['Kararı değişen sahte haber']} |")
        md.append("")
        print(f"\n== {surum} ==\n", mc_df.round(4).to_string(index=False), "\n", ky_df.round(4).to_string(index=False))
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--processed", default="handoff/isot_processed.csv")
    ap.add_argument("--out", default="comparison")
    ap.add_argument("--sadece-tablo", action="store_true", help="veriyi okuma, yalnızca JSON'lardan tablo üret")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    tablo = sonuclari_oku()
    tablo.to_csv(out / "karsilastirma_tablosu.csv", index=False)
    md = ["# Model karşılaştırması (ISOT, %70/15/15 bölme, random_state=42)\n", markdown_tablo(tablo)]
    print(tablo.drop(columns=["Sorumlu"]).round(4).to_string(index=False))

    veri_var = (Path(args.splits) / "test.csv").exists() or Path(args.processed).exists()
    if not args.sadece_tablo and veri_var:
        md.append("## Ek testler (kayıtlı modellerle)\n")
        md.append(veri_gerektiren_testler(args.splits, args.processed, out))
    elif not args.sadece_tablo:
        print("\nVeri bulunamadı: McNemar ve kaynak bağımlılığı testleri atlandı.")

    (out / "karsilastirma.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nYazıldı: {out}/karsilastirma_tablosu.csv, {out}/karsilastirma.md")


if __name__ == "__main__":
    main()
