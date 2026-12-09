# ISOT Fake News: Gerçek ve Sahte Haber Sınıflandırma

ISOT Fake News Dataset üzerinde gerçek/sahte haber sınıflandırma projesi.

| Dosya / Klasör | İçerik |
|---|---|
| `ISOT_Fake_News_Analysis.ipynb` | Veri analizi: veri setinin indirilmesi, keşifsel veri analizi ve kaynak/ajans ipucu taraması |
| `ISOT_Fake_News_Full_Models.ipynb` | Kaynak temizliği, referans model denemeleri ve devir dosyalarının üretilmesi |
| `handoff/` | Model geliştirme aşaması için devir paketi: veri hazırlama kodu ve bilinmesi gerekenler |

**Başlamak için:** [`handoff/README.md`](handoff/README.md) dosyasını okuyun. Veri dosyaları depoda yoktur; paylaşılan Drive klasöründen veya Kaggle'dan nasıl alınacağı orada anlatılmaktadır.
Handoff dosyasındaki yönergeleri izleyerek veriyi hazırladıktan sonra veri kümesini **%70 eğitim, %15 doğrulama ve %15 test** olarak böldüm. Hazır bölmeler `splits/` klasöründedir.

| `ISOT_Naive_Bayes.ipynb` | Multinomial Naive Bayes: parametre seçimi, test sonuçları, en belirleyici sözcükler. Sonuçlar `artifacts_nb/` klasöründe. |
