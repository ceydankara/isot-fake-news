# ISOT Fake News: Model Geliştirme Aşaması İçin Devir Notu

Bu klasör, veri analizi aşamasının çıktısıdır. Amacı, model geliştirme aşamasında verinin yeniden hazırlanmasına gerek kalmadan doğrudan modellemeye geçilebilmesidir.

Projedeki notebook'lar:

| Notebook | İçerik |
|---|---|
| `../ISOT_Fake_News_Analysis.ipynb` | **Veri analizi:** veri setinin indirilmesi, keşifsel veri analizi (satır sayıları, boş/tekrar kayıtlar, sınıf, `subject` ve tarih dağılımları) ve kaynak/ajans ipucu taraması |
| `../ISOT_Fake_News_Full_Models.ipynb` | Yukarıdakilere ek olarak kaynak temizliği, referans model denemeleri (Bölüm 5'teki çıta) ve bu klasördeki çıktıların üretilmesi (Bölüm 14) |

Bu not, model geliştirme aşamasında bilinmesi gerekenleri özetler. Grafikler ve ayrıntılı tablolar notebook'lardadır.

## 1. Klasördeki dosyalar

| Dosya | Ne işe yarar |
|---|---|
| `source_cleaning.py` | Veriyi ham CSV'lerden hazırlayan ve kaynak işaretlerini temizleyen kod. Yeni bir haberi tahmin etmeden önce de **mutlaka** bu temizlik uygulanmalı. |
| `README.md` | Bu not |
| `isot_processed.csv` | Modellemeye hazır veri (38.627 haber). **GitHub'da yoktur** (193 MB, GitHub'ın 100 MB sınırını aşıyor). Paylaşılan Drive klasöründen indirilebilir veya ham veriden birebir aynısı üretilebilir (Bölüm 2). |

## 2. Veriyi edinme

### Yol A (önerilen): Paylaşılan Drive klasöründen indirin

`Fake.csv`, `True.csv` ve hazır `isot_processed.csv` dosyaları paylaşılan bir Google Drive klasöründedir. **Klasörün linki ayrıca iletilmiştir** (link bu depoda paylaşılmamaktadır).

- **Kendi bilgisayarınızda:** `isot_processed.csv` dosyasını indirip doğrudan okuyun:

  ```python
  import pandas as pd
  df = pd.read_csv("isot_processed.csv", keep_default_na=False)
  train = df[df.split == "train"]
  test  = df[df.split == "test"]
  ```

- **Google Colab'da:** Paylaşılan klasör kendi Drive'ınızda otomatik görünmez. Önce Drive'da klasöre sağ tıklayıp **"Drive'a kısayol ekle"** → **Drive'ım** seçin. Sonra Colab'da:

  ```python
  from google.colab import drive
  drive.mount("/content/drive")

  import pandas as pd
  df = pd.read_csv("/content/drive/MyDrive/<klasör-adı>/isot_processed.csv", keep_default_na=False)
  ```

  `<klasör-adı>` yerine Drive'daki klasörün adını yazın.

`keep_default_na=False` parametresi önemli. Verilmezse "NA" veya "null" gibi metinler boş değer (NaN) olarak okunabilir.

### Yol B: Ham veriden kendiniz üretin

Drive'a erişiminiz yoksa veya verinin nasıl üretildiğini görmek isterseniz:

**Adım 1: Ham veriyi indirin.** Kaggle'dan ISOT veri setini indirin: <https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset>. Zip'ten çıkan `Fake.csv` ve `True.csv` dosyalarını proje klasörüne (bu klasörün bir üstüne) koyun. Bu dosyalar da boyutları nedeniyle GitHub'a konmaz.

**Adım 2: İşlenmiş veriyi üretin.** `handoff/` klasöründeyken:

```python
import pandas as pd
from source_cleaning import build_model_dataset, make_split

df, report = build_model_dataset("../Fake.csv", "../True.csv")
df["split"] = make_split(df)
df = df.rename_axis("id").reset_index()

train = df[df.split == "train"]
test  = df[df.split == "test"]
print(report)   # her adımda kaç haber kaldı
```

Bu kod, analiz aşamasındaki satırların ve eğitim/test bölünmesinin **birebir aynısını** üretir. Bu, `ISOT_Fake_News_Full_Models.ipynb` notebook'unun 14. bölümünde otomatik olarak doğrulanmıştır. Çalışması yaklaşık 1 dakika sürer ve `pandas` ile `scikit-learn` kütüphanelerini gerektirir.

İsterseniz sonucu bir kez CSV olarak kaydedip sonraki seferlerde oradan okuyabilirsiniz:

```python
df[["id", "title", "raw_text", "clean_text", "label", "split"]].to_csv("isot_processed.csv", index=False)
df = pd.read_csv("isot_processed.csv", keep_default_na=False)
```

`keep_default_na=False` parametresi önemli. Verilmezse "NA" veya "null" gibi metinler boş değer (NaN) olarak okunabilir.

**Google Colab'da:** Depoyu klonlayın, ham CSV'leri Colab'a yükleyin ve modülü içe aktarılabilir yapın:

```python
!git clone <depo-adresi>
%cd <depo-klasörü>/handoff
from google.colab import files
files.upload()          # Fake.csv ve True.csv dosyalarını seçin (handoff/ klasörüne yüklenir)
from source_cleaning import build_model_dataset, make_split
df, report = build_model_dataset("Fake.csv", "True.csv")
```

## 3. Sütunlar

| Sütun | Açıklama |
|---|---|
| `id` | Haber numarası (0'dan başlar) |
| `title` | Haber başlığı |
| `raw_text` | Ham metin (yalnızca baştaki ve sondaki boşluklar kırpıldı) |
| `clean_text` | Kaynak işaretleri silinmiş metin. **Modelleme için bu sütunu kullanın.** |
| `label` | **0 = Gerçek, 1 = Sahte** |
| `split` | `train` veya `test` |

`build_model_dataset()` ayrıca `text`, `subject` ve `date` sütunlarını da döndürür. **`subject` ve `date` sütunlarını modelde kullanmayın** (nedeni Bölüm 6'da).

**Sınıf ve bölünme dağılımı**

| | Gerçek (0) | Sahte (1) | Toplam |
|---|---|---|---|
| train | 16.951 | 13.950 | 30.901 |
| test | 4.238 | 3.488 | 7.726 |
| **Toplam** | 21.189 | 17.438 | 38.627 |

Bölünme %80 eğitim / %20 test oranında, sınıf oranları korunarak (stratified) ve `random_state=42` ile yapıldı. **Lütfen aynı `split` sütununu kullanın.** Böylece sonuçlarınız Bölüm 7'deki referans çıtayla karşılaştırılabilir olur. Test kümesine yalnızca en sonda, bir kez bakın. Model ve hiperparametre seçimini eğitim kümesinde çapraz doğrulama (cross-validation) ile yapın.

## 4. Veri analizinin temel bulguları

- Ham veride **44.898** haber var: 23.481 sahte (%52,3) ve 21.417 gerçek (%47,7). Sınıflar kabaca dengeli.
- Hiçbir sütunda `NaN` yok, ancak **631** haberin metni boş (630'u sahte; çoğu yalnızca video/görsel paylaşımı).
- Metni birebir aynı **5.628** tekrar kayıt var. Çoğu sahte haberlerde: aynı haber farklı `subject` altında yeniden yayınlanmış. Aynı metnin hem gerçek hem sahte etiketli olduğu çelişkili kayıt yok.
- `subject` kategorileri iki sınıf arasında **hiç örtüşmüyor** (gerçek: `politicsNews`, `worldnews`; sahte: diğer 6 kategori).
- Tarih aralıkları farklı: gerçek haberler 2016-01 – 2017-12, sahte haberler 2015-03 – 2018-02. Sahte dosyasında karışık tarih formatları ve tarih yerine URL yazılmış 10 bozuk satır var.
- Gerçek haberlerin **%99,2'si** metin başında `ŞEHİR (Reuters) -` imzası taşıyor, sahte haberlerde bu imza hiç yok. Sahte haberlerin yaklaşık **%51'i** `Featured image via ...` gibi görsel künyeleriyle bitiyor.

## 5. Veriye uygulanan ön işleme

44.898 ham haberden şu adımlarla 38.627 haber kaldı:

1. Metni boş olan 631 kayıt atıldı (630'u sahte).
2. Metni birebir aynı olan 5.628 tekrar kayıt atıldı.
3. Kaynak temizliği uygulandı (aşağıda).
4. Temizlikten sonra boş kalan veya birbirinin kopyasına dönüşen 12 kayıt atıldı.

**Kaynak temizliği neleri siler?** (`source_cleaning.py`, 9 kural)
- Metin başındaki ajans imzası: `WASHINGTON (Reuters) -`
- Parantez içindeki ajans adları: `(Reuters)`, `(AP)`
- Reuters'ın Twitter açıklama şablonu ve sponsor notu
- Künyeler: `Reporting by ...; Editing by ...`
- Görsel ve fotoğraf kredileri: `Featured image via ...`
- Metnin sonundaki kaynak etiketleri (`Via:`, `Source:`) ve `21st Century Wire says` site imzası

Metin içinde geçen atıflar (`told Reuters`, `Reuters/Ipsos poll`) bilerek silinmedi, çünkü haber içeriğinin parçası.

## 6. Mutlaka bilinmesi gerekenler (veri sızıntısı)

- **`raw_text` ile eğitim yapmayın.** Hiç model kullanmadan sadece "`(Reuters)` geçiyorsa gerçektir" kuralı **%99,6 doğruluk** veriyor. Ham metinle alınan yüksek skorlar kaynağı tanımaktan geliyor, içeriği anlamaktan değil.
- **`subject` ve `date` sütunlarını kullanmayın.** İkisi de etiketi doğrudan ele veriyor (Bölüm 4).
- **`clean_text` içinde hâlâ tarz izleri var.** Bunlar ajans imzası olmadığı için silinmedi. Ancak sınıflar arasında çok farklı dağılıyorlar:

  | İz | Gerçek % | Sahte % |
  |---|---|---|
  | `@kullanıcı` | 1,3 | 26,9 |
  | `pic.twitter.com` | 0,0 | 15,4 |
  | URL (`http...`) | 0,0 | 14,4 |
  | Metin içinde "Reuters" kelimesi | 22,0 | 1,0 |

  Bir deneyde bunların maskelenmesini öneriyoruz. Örneğin URL'ler `<URL>`, kullanıcı adları `<USER>` ile değiştirilebilir.
- **Tahmin anında da aynı temizlik uygulanmalı:**

  ```python
  from source_cleaning import clean_source_cues
  text = clean_source_cues(new_article)
  ```

  Uygulanmazsa model, eğitimde hiç görmediği `(Reuters)` gibi ipuçlarıyla karşılaşır.

## 7. Referans çıta (ön deneme)

Aşağıdaki sonuçlar, verinin modellenebilir olduğunu ve kaynak sızıntısının etkisini görmek için yapılan basit bir ön denemedir. Kapsamlı bir model çalışması değildir; geliştirilecek modeller için **geçilmesi gereken çıta** olarak kullanılabilir.

Sonuçlar `clean_text` üzerinde ve aynı `test` kümesinde alındı. Pozitif sınıf **Sahte (1)**: Precision, Recall ve F1 sahte sınıf için hesaplandı.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **TF-IDF + Linear SVM** | 0,9851 | 0,9896 | 0,9774 | **0,9834** |
| TF-IDF + Logistic Regression | 0,9780 | 0,9865 | 0,9644 | 0,9754 |
| TF-IDF + Multinomial NB | 0,9458 | 0,9454 | 0,9338 | 0,9396 |

Bu sonuçlarda kullanılan TF-IDF ayarları: `lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=3, max_df=0.9, max_features=100_000, sublinear_tf=True`. Modeller scikit-learn'ün varsayılan ayarlarıyla kullanıldı (Logistic Regression için yalnızca `max_iter=2000`), hiperparametre ayarı yapılmadı.

Karşılaştırma için: aynı modeller `raw_text` ile F1 = 0,9942 / 0,9845 / 0,9499 verdi. Bu skorlar sızıntı nedeniyle **olduğundan iyimser**, hedef olarak alınmamalı.

**Kaynak bağımlılığı testi:** Test kümesindeki sahte haberlerin başına `WASHINGTON (Reuters) - ` eklendi. `raw_text` ile eğitilen SVM'in bu haberleri sahte olarak bulma oranı %99,0'dan %88,2'ye düştü. Temiz metinle eğitilen model ise etkilenmedi. Yeni geliştirilen modellerde de bu testi tekrarlamanızı öneriyoruz.

## 8. Sınırlılıklar ve öneriler

- Model **haberin doğru olup olmadığını kontrol etmez.** Yalnızca metnin bu veri setindeki Reuters haberlerine mi, yoksa sahte haber sitelerinin metinlerine mi benzediğini ölçer. Skorların yüksek olmasının büyük kısmı **yazım tarzı farkından** geliyor.
- Tüm gerçek haberler tek bir kaynaktan (Reuters) ve 2016–2017 dönemine ait. Başka kaynaklardan gelen haberlerde başarı muhtemelen düşer.
- Öneriler:
  1. Tarz izlerini (URL, `@kullanıcı`, `pic.twitter.com`) maskeleyerek ayrı bir deney yapın.
  2. Hiperparametreleri eğitim kümesinde `GridSearchCV` ile ayarlayın.
  3. Transformer tabanlı modelleri (ör. BERT, DistilBERT) `clean_text` üzerinde deneyin ve sonuçları yukarıdaki çıtayla karşılaştırın.
  4. Modeli farklı kaynaklardan toplanmış başka bir veri setinde test edin (ör. LIAR, FakeNewsNet).
