# Değerlendirme Bölümü Taslağı

## 1. Değerlendirme Metrikleri
Bu çalışmada sahte haber tespiti problemi ikili sınıflandırma problemi olarak ele alınmıştır. Modellerin performansını değerlendirmek amacıyla doğruluk (accuracy), sahte sınıfı için kesinlik (precision), sahte sınıfı için duyarlılık (recall), sahte sınıfı için F1-skoru (F1-score), makro ortalama F1-skoru (macro-F1) ve karışıklık matrisi (confusion matrix) kullanılmıştır.

### 1.1 Accuracy
Doğruluk metriği, modelin tüm örnekler üzerindeki genel doğru tahmin oranını göstermektedir. Ancak tek başına accuracy değeri, hangi sınıfta hata yapıldığını açıklamak için yeterli değildir.

**Yorum şablonu:**
> [MODEL ADI] modeli için test doğruluğu **[BURAYA SONUÇ GELECEK]** olarak elde edilmiştir. Bu değer, modelin tüm test örnekleri üzerindeki genel başarısını göstermektedir.

### 1.2 Precision (Sahte Sınıfı)
Precision, modelin sahte olarak tahmin ettiği haberlerin ne kadarının gerçekten sahte olduğunu ölçmektedir. Bu metrik, özellikle gerçek haberlerin yanlış şekilde sahte olarak işaretlenmesi durumlarını değerlendirmek açısından önemlidir.

**Yorum şablonu:**
> [MODEL ADI] modeli için sahte sınıfı precision değeri **[BURAYA SONUÇ GELECEK]** bulunmuştur. Bu sonuç, modelin sahte etiketi verdiği haberler arasında doğru tahmin oranını ifade etmektedir.

### 1.3 Recall (Sahte Sınıfı)
Recall, test kümesindeki gerçek sahte haberlerin ne kadarının doğru biçimde yakalandığını göstermektedir. Sahte haber tespiti bağlamında, yanıltıcı içeriğin gözden kaçırılmaması için recall değeri kritik öneme sahiptir.

**Yorum şablonu:**
> [MODEL ADI] modeli için sahte sınıfı recall değeri **[BURAYA SONUÇ GELECEK]** olarak ölçülmüştür. Bu değer, mevcut sahte haberlerin ne kadarının doğru şekilde tespit edildiğini göstermektedir.

### 1.4 F1-score (Sahte Sınıfı)
F1-skoru, precision ve recall değerlerinin harmonik ortalamasıdır. Bu çalışma kapsamında temel karşılaştırma metriği olarak **sahte sınıfı için test F1-skoru** seçilmiştir.

**Yorum şablonu:**
> [MODEL ADI] modeli için sahte sınıfına ait F1-skoru **[BURAYA SONUÇ GELECEK]** olarak bulunmuştur. Bu metrik, precision ve recall arasındaki dengeyi özetlemektedir.

### 1.5 Macro-F1
Macro-F1, her iki sınıf için hesaplanan F1 değerlerinin aritmetik ortalamasını verir. Böylece yalnızca tek sınıfa odaklanmak yerine genel sınıf dengesi hakkında da bilgi sağlar.

**Yorum şablonu:**
> [MODEL ADI] modeli için macro-F1 değeri **[BURAYA SONUÇ GELECEK]** olarak hesaplanmıştır. Bu sonuç, modelin her iki sınıf üzerindeki dengeli başarısını göstermektedir.

### 1.6 Confusion Matrix
Karışıklık matrisi, doğru ve yanlış sınıflandırmaların dağılımını ayrıntılı olarak göstermektedir. Bu çalışmada matris yapısı `[[TN, FP], [FN, TP]]` şeklindedir.

- **TN (True Negative):** Gerçek haberin doğru biçimde gerçek olarak sınıflandırılması
- **FP (False Positive):** Gerçek haberin yanlış biçimde sahte olarak sınıflandırılması
- **FN (False Negative):** Sahte haberin yanlış biçimde gerçek olarak sınıflandırılması
- **TP (True Positive):** Sahte haberin doğru biçimde sahte olarak sınıflandırılması

**Yorum şablonu:**
> [MODEL ADI] modeline ait karışıklık matrisi incelendiğinde, **[BURAYA SONUÇ GELECEK]** adet doğru gerçek haber, **[BURAYA SONUÇ GELECEK]** adet yanlış sahte tahmini, **[BURAYA SONUÇ GELECEK]** adet kaçırılan sahte haber ve **[BURAYA SONUÇ GELECEK]** adet doğru sahte haber tespiti görülmektedir.

## 2. Neden Ana Metrik Olarak Sahte Sınıfı F1-skoru Seçilmiştir?
Bu projede asıl amaç, sahte haberlerin mümkün olduğunca doğru biçimde tespit edilmesidir. Bu nedenle değerlendirme yalnızca genel doğruluk üzerinden yapılmamıştır. Sahte haber tespiti senaryosunda iki tür hata özellikle önemlidir:

1. **Sahte haberi gerçek sanmak (FN):** Zararlı veya yanıltıcı içeriğin tespit edilememesine yol açar.
2. **Gerçek haberi sahte sanmak (FP):** Güvenilir içeriğin yanlış biçimde olumsuz etiketlenmesine neden olur.

Sadece precision değeri kullanılırsa modelin sahte dediği örneklerde ne kadar doğru olduğu görülür; ancak kaç sahte haberi kaçırdığı anlaşılmaz. Sadece recall değeri kullanılırsa bu kez sahte haberleri yakalama başarısı görülür; ancak ne kadar yanlış alarm verildiği gözden kaçabilir. F1-skoru bu iki ölçütü birlikte değerlendirdiği için daha dengeli ve amaca uygun bir ölçüm sunmaktadır.

Bu nedenle çalışmada ana karşılaştırma metriği olarak **test kümesinde sahte sınıfı için F1-skoru** kullanılmıştır.

## 3. Grafiklerin Yorumlanması İçin Taslak Metinler

### 3.1 Model Başarı Grafiği (Sahte Sınıfı F1)
Model başarı grafiğinde üç sınıflandırıcının ham metin ve temizlenmiş metin deneylerindeki sahte sınıfı F1-skorları karşılaştırılmaktadır.

**Yorum şablonu:**
> Şekil [BURAYA ŞEKİL NUMARASI GELECEK]'de üç modelin sahte sınıfı için test F1-skorları karşılaştırılmıştır. Buna göre en yüksek F1 değeri **[BURAYA SONUÇ GELECEK]** modeli tarafından elde edilmiştir. Ham ve temizlenmiş metin sonuçları birlikte değerlendirildiğinde, ön işleme adımlarının performansa etkisi **[BURAYA SONUÇ GELECEK]** şeklinde yorumlanmıştır.

### 3.2 Karışıklık Matrisi Grafikleri
Her model için çizilen karışıklık matrisi görselleri, hangi hata türlerinin daha sık yapıldığını göstermektedir.

**Yorum şablonu:**
> Şekil [BURAYA ŞEKİL NUMARASI GELECEK]'de [MODEL ADI] modeline ait karışıklık matrisi verilmiştir. Matris incelendiğinde modelin özellikle **[BURAYA SONUÇ GELECEK]** türü hatalarda daha başarılı / daha zayıf olduğu görülmektedir. Bu durum modelin sahte haberleri ayırt etme davranışı hakkında daha ayrıntılı bilgi sunmaktadır.

### 3.3 Ham ve Temizlenmiş Metin Deneylerinin Karşılaştırılması
Bu projede deneyler hem ham metin hem de kaynak işaretleri temizlenmiş metinler üzerinde yürütüldüğünden, elde edilen grafikler ön işlemenin etkisini de göstermektedir.

**Yorum şablonu:**
> Ham ve temizlenmiş metin deneyleri karşılaştırıldığında, [MODEL ADI] modeli için performansın **[BURAYA SONUÇ GELECEK]** yönde değiştiği görülmüştür. Bu bulgu, kaynak işaretlerinin modele katkısı veya bağımlılığı hakkında yorum yapmayı mümkün kılmaktadır.

## 4. Bölüm Sonu Kısa Değerlendirme Taslağı
> Bu bölümde kullanılan değerlendirme metrikleri yardımıyla üç farklı makine öğrenmesi modelinin performansı karşılaştırılmıştır. Elde edilen sonuçlar, sahte sınıfı için F1-skorunun proje amacı açısından en anlamlı özet ölçüt olduğunu göstermektedir. Grafikler ve karışıklık matrisleri birlikte değerlendirildiğinde, her modelin güçlü ve zayıf yönleri daha ayrıntılı biçimde yorumlanabilmektedir. Nihai sayısal sonuçlar ilgili tablo ve şekillerde sunulacaktır.
