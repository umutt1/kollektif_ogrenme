# CodeMMLU üzerinde SFT Ensembles

İki alan uzmanından genel bir öğrenciye bilgi aktarımını ve eğitim yanıtlarına kısa gerekçe eklemenin etkisini karşılaştırır. Ana deney [CodeMMLU_IP13_2_L4.ipynb](CodeMMLU_IP13_2_L4.ipynb) içindedir.

## Colab ile çalıştırma

1. Defteri indirip Google Colab'da açın. Yeni bir L4 veya A100 GPU oturumu seçin.
2. Tümünü çalıştır seçeneğini kullanın ve Google Drive bağlantısına izin verin. Model ağırlıkları ilk çalışmada indirilir. GPU kullanımı Colab bakiyesini tüketebilir.
3. Veriler deftere gömülüdür. Ayrı ZIP gerekmez. Ara kayıtlar Drive'ım / CodeMMLU_IP13_2 altında tutulur. Kesintide aynı defteri aynı hesapla yeniden çalıştırın.
4. Son hücre CodeMMLU_IP13_2_Sonuclar.zip dosyasını üretir. GPU oturumunu sonlandırın.

## Deney düzeni

[Fsoft-AIC/CodeMMLU](https://huggingface.co/datasets/Fsoft-AIC/CodeMMLU) (MIT) test bölümünden proje için ayrılan 5.000 eğitim, 200 doğrulama ve 500 test sorusu kullanılır. Bu sayılar resmî benchmark sonucunu temsil etmez. Aynı test soruları önceki deneylerde de kullanılmıştır.

Qwen2.5-7B-Instruct eğitim soruları için açıklama üretir. Genel SFT modeli ve iki alan uzmanı Qwen2.5-1.5B-Instruct tabanlı LoRA adaptörleridir. Her iki deney kolunda da genel model bütün soruları görür. Her uzman kendi 2.500 sorusunu görür. Hibrit kolda filtreden geçen örneklerin kaybında harfin payı %70, açıklamalı yanıtın payı %30'dur.

OPD ve etiketli çapraz entropi eklenen OPD üçer tohumla karşılaştırılır. Model seçimi doğrulama sonuçlarına dayanır. test.csv grup içi, etki.csv gruplar arası sonuçları içerir. Üretim ve eğitim GPU sürümlerine göre değişebilir.

## Kaynaklar

- [CodeMMLU veri kartı ve lisans](https://huggingface.co/datasets/Fsoft-AIC/CodeMMLU)
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
