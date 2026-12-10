
# Logistic Regression çıktıları

`python lr_model.py` ile üretildi (aynı bölme: %70/15/15, random_state=42).
`clean` = kaynak izleri silinmiş metin (asıl sonuç), `raw` = ham metin (sızıntı karşılaştırması).

| Dosya | İçerik |
|---|---|
| lr_results.json | Seçilen ayarlar, doğrulama ve test ölçümleri, karışıklık matrisi |
| lr_grid_*.csv | Doğrulama kümesinde denenen tüm ayarlar ve sonuçları |
| lr_top_terms_*.csv | Modelin en çok baktığı 30'ar kelime (sahte / gerçek yönünde) |
| lr_test_errors_*.csv | Yanlış tahmin edilen test haberleri (hata analizi için) |
| lr_model_*.joblib, lr_tfidf_*.joblib | Eğitilmiş model ve TF-IDF |
