# Linear SVM çıktıları

`python svm_model.py` ile üretildi (aynı bölme: %70/15/15, random_state=42; TF-IDF ayarları `nb_model.py` ile aynı).
`clean` = kaynak izleri silinmiş metin (asıl sonuç), `raw` = ham metin (sızıntı karşılaştırması).

| Dosya | İçerik |
|---|---|
| svm_results.json | Seçilen ayarlar, doğrulama ve test ölçümleri, karışıklık matrisi, kaynak bağımlılığı testi |
| svm_grid_*.csv | Doğrulama kümesinde denenen tüm ayarlar (C × ngram × min_df) ve sonuçları |
| svm_top_terms_*.csv | Modelin en çok baktığı 30'ar kelime ve katsayıları (sahte / gerçek yönünde) |
| svm_test_errors_*.csv | Yanlış tahmin edilen test haberleri ve SVM karar skoru (hata analizi için) |
| svm_model_*.joblib, svm_tfidf_*.joblib | Eğitilmiş model ve TF-IDF |
