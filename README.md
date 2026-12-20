# ISOT Fake News: Gerçek ve Sahte Haber Sınıflandırma

ISOT Fake News Dataset üzerinde gerçek/sahte haber sınıflandırma projesi.

| Dosya / Klasör | İçerik |
|---|---|
| `ISOT_Fake_News_Analysis.ipynb` | Veri analizi: veri setinin indirilmesi, keşifsel veri analizi ve kaynak/ajans ipucu taraması |
| `ISOT_Fake_News_Full_Models.ipynb` | Kaynak temizliği, referans model denemeleri ve devir dosyalarının üretilmesi |
| `handoff/` | Model geliştirme aşaması için devir paketi: veri hazırlama kodu ve bilinmesi gerekenler |
| `ISOT_Naive_Bayes.ipynb` | Multinomial Naive Bayes: parametre seçimi, test sonuçları, en belirleyici sözcükler. Sonuçlar `artifacts_nb/` klasöründe. |
| `lr_model.py` | Logistic Regression: C, class_weight, ngram ve min_df doğrulama kümesinde seçilir, test bir kez ölçülür. Çalıştırma: `python lr_model.py`. Sonuçlar `artifacts_lr/` klasöründe. |
| `artifacts_lr/` | Logistic Regression sonuçları: `lr_results.json`, en belirleyici kelimeler, yanlış tahminler ve eğitilmiş modeller |
| `svm_model.py` | Linear SVM (LinearSVC): C, ngram ve min_df doğrulama kümesinde seçilir, test bir kez ölçülür; ayrıca kaynak bağımlılığı testi yapılır. Çalıştırma: `python svm_model.py`. Sonuçlar `artifacts_svm/` klasöründe. |
| `compare_models.py` | Üç modelin test sonuçlarını tek tabloda birleştirir (`comparison/karsilastirma.md`, `karsilastirma_tablosu.csv`); veri varsa McNemar testi ve üç model için kaynak bağımlılığı testi ekler. Çalıştırma: `python compare_models.py`. |

**Başlamak için:** [`handoff/README.md`](handoff/README.md) dosyasını okuyun. Veri dosyaları depoda yoktur; paylaşılan Drive klasöründen veya Kaggle'dan nasıl alınacağı orada anlatılmaktadır.
Handoff dosyasındaki yönergeleri izleyerek veriyi hazırladıktan sonra veri kümesini **%70 eğitim, %15 doğrulama ve %15 test** olarak böldüm. Hazır bölmeler `splits/` klasöründedir.


## Değerlendirme ve Görselleştirme

| Dosya / Klasör | İçerik |
|---|---|
| `evaluation/` | Ortak değerlendirme metrikleri, grafik fonksiyonları ve doğruluk testleri. |
| `figures/` | Modellerin ham ve temizlenmiş metin deneylerine ait başarı grafikleri ve karışıklık matrisleri. |
| `reports/` | Kaynakça doğrulama raporu ve değerlendirme bölümü taslağı. |

Değerlendirmede Accuracy, Precision, Recall, F1-score, Macro-F1 ve Confusion Matrix kullanılmıştır. Ana karşılaştırma metriği sahte sınıfına ait test F1-score değeridir.

Grafikleri yeniden oluşturmak için:

```bash
python -m evaluation.plots
```

Değerlendirme fonksiyonlarını test etmek için:

```bash
python -m unittest evaluation.test_evaluation
```
