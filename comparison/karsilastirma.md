# Model karşılaştırması (ISOT, %70/15/15 bölme, random_state=42)

### Temiz (kaynak izleri silinmiş) metin – test kümesi

| Sıra | Model | Accuracy | Precision (sahte) | Recall (sahte) | **F1 (sahte)** | Macro-F1 | ROC-AUC | FP | FN | Seçilen ayarlar |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Linear SVM | 0,9871 | 0,9946 | 0,9767 | **0,9855** | 0,9869 | 0,9988 | 14 | 61 | C=10.0, ngram_range=[1, 2], min_df=2 |
| 2 | Logistic Regression | 0,9865 | 0,9938 | 0,9763 | 0,9850 | 0,9864 | 0,9988 | 16 | 62 | C=1000.0, class_weight=None, ngram_range=[1, 2], min_df=2 ⚠ |
| 3 | Multinomial Naive Bayes | 0,9565 | 0,9511 | 0,9526 | 0,9519 | 0,9561 | – | 128 | 124 | alpha=0.001, ngram_range=[1, 2], min_df=1 ⚠ |

### Ham (sızıntılı) metin – test kümesi

| Sıra | Model | Accuracy | Precision (sahte) | Recall (sahte) | **F1 (sahte)** | Macro-F1 | ROC-AUC | FP | FN | Seçilen ayarlar |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Linear SVM | 0,9947 | 0,9988 | 0,9893 | **0,9940** | 0,9946 | 0,9998 | 3 | 28 | C=3.0, ngram_range=[1, 2], min_df=1 |
| 2 | Logistic Regression | 0,9945 | 0,9988 | 0,9889 | 0,9939 | 0,9944 | 0,9998 | 3 | 29 | C=1000.0, class_weight=balanced, ngram_range=[1, 2], min_df=1 ⚠ |
| 3 | Multinomial Naive Bayes | 0,9658 | 0,9636 | 0,9606 | 0,9621 | 0,9655 | – | 95 | 103 | alpha=0.001, ngram_range=[1, 2], min_df=3 ⚠ |

Pozitif sınıf: Sahte (1). FP = sahte sanılan gerçek haber, FN = kaçırılan sahte haber. ⚠ = seçilen ana parametre denenen aralığın kenarında.

### Kaynak sızıntısının etkisi (test F1, sahte sınıfı)

| Model | Temiz | Ham | Fark (ham − temiz) |
|---|---|---|---|
| Linear SVM | 0,9855 | 0,9940 | 0,0085 |
| Logistic Regression | 0,9850 | 0,9939 | 0,0089 |
| Multinomial Naive Bayes | 0,9519 | 0,9621 | 0,0102 |

## Ek testler (kayıtlı modellerle)

### McNemar testi – Temiz (kaynak izleri silinmiş) metin

| Model 1 | Model 2 | Yalnız Model 1 yanlış | Yalnız Model 2 yanlış | p-değeri | Anlamlı mı? |
|---|---|---|---|---|---|
| Multinomial Naive Bayes | Logistic Regression | 202 | 28 | 1.1e-33 | Evet |
| Multinomial Naive Bayes | Linear SVM | 207 | 30 | 1e-33 | Evet |
| Logistic Regression | Linear SVM | 9 | 6 | 0.61 | Hayır |

### Kaynak bağımlılığı testi – Temiz (kaynak izleri silinmiş) metinle eğitilen modeller

| Model | Sahte bulma oranı (önce) | İmza eklenince | Kararı değişen |
|---|---|---|---|
| Multinomial Naive Bayes | %95,3 | %95,1 | 5 |
| Logistic Regression | %97,6 | %96,3 | 35 |
| Linear SVM | %97,7 | %96,5 | 30 |

### McNemar testi – Ham (sızıntılı) metin

| Model 1 | Model 2 | Yalnız Model 1 yanlış | Yalnız Model 2 yanlış | p-değeri | Anlamlı mı? |
|---|---|---|---|---|---|
| Multinomial Naive Bayes | Logistic Regression | 171 | 5 | 2.9e-44 | Evet |
| Multinomial Naive Bayes | Linear SVM | 172 | 5 | 1.5e-44 | Evet |
| Logistic Regression | Linear SVM | 1 | 0 | 1 | Hayır |

### Kaynak bağımlılığı testi – Ham (sızıntılı) metinle eğitilen modeller

| Model | Sahte bulma oranı (önce) | İmza eklenince | Kararı değişen |
|---|---|---|---|
| Multinomial Naive Bayes | %96,1 | %95,4 | 18 |
| Logistic Regression | %98,9 | %93,0 | 153 |
| Linear SVM | %98,9 | %91,9 | 183 |
