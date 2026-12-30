# CodeMMLU üzerinde SFT Ensembles

İki alan uzmanından genel bir öğrenciye bilgi aktarımını ve eğitim yanıtlarına kısa gerekçe eklemenin etkisini karşılaştırır. Ana deney [CodeMMLU_IP13_2_L4.ipynb](07_Final_Experiment/CodeMMLU_IP13_2_L4.ipynb) içindedir.

## Teslim dosyaları

- [Proje raporu (IEEE, PDF)](Teslim/Proje_Raporu_IEEE.pdf)
- [SFT Ensembles ve OPD sunumu (PDF)](Teslim/SFT_Ensembles_ve_OPD.pdf)
- [Yapay Zeka Kullanım Analizi (PDF)](Teslim/Yapay_Zeka_Kullanim_Analizi.pdf)

YZ Kullanım Raporu (297 sayfalık sohbet kaydı) yalnızca öğretim üyesine iletilen ZIP dosyasında yer alır. Kişisel yazışmalar herkese açık depoda paylaşılmamıştır.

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

## Proje haritası

Numaralar proje aşamalarını gösterir. **Finali çalıştırmak için yalnızca 07 gerekir.** Eğitim yapmadan incelemek için 08 ile başlayın. İP numaraları özgün iş paketlerine karşılık gelir.

| Klasör | İçerik ve deney kararı |
|---|---|
| [01 · Veri hazırlama](01_Data_Preparation) | İP5.1 ile CodeMMLU ayrımı. [Dağılım](08_Results/IP51/dagilim.csv) içinde ikinci uzman için 1.800 prensip, 420 API ve 280 SQL sorusu bulunur. MathQA İP4 önceki veri hazırlama çalışmasıdır. |
| [02 · Pilotlar](02_Pilot_Experiments) | [0.5B ve 1.5B ön testi](08_Results/Pilot_Qwen/sonuclar.csv), [1.5B pilotu](08_Results/Pilot_15B/sonuclar.csv) ve alternatif ARC alan denemesi. |
| [03 · SFT](03_SFT_Training) | İP6 genel model, İP7 iki uzman, İP7.1 [öğrenme oranı seçimi](08_Results/IP71/secilen.csv). |
| [04 · OPD](04_OPD_Experiments) | İP8.1–8.7 öğretmen kontrolü, öğrenci eğitimi, güven ve kararlılık deneyleri. İP9.1–9.2 uzun koşular ve [İP10 ilk test](08_Results/IP10/ozet.csv). |
| [05 · Hiperparametreler](05_Hyperparameter_Optimization) | İP11 taslağını kapsayan İP12. [LoRA rank 8, 16, 32](08_Results/IP12/sft_rank.csv) ve [OPD batch 4, 8, 16](08_Results/IP12/opd_batch.csv) taramasında genel SFT’nin %62 doğrulama başarısı aşılamadı. Dosya adında A100 geçse de kayıtlı koşu L4 üzerindedir. |
| [06 · Veri zenginleştirme](06_Data_Enrichment) | İP13.1 pilotunda 100 eğitim sorusunda [1.5B ve 7B üretimleri](08_Results/IP13_1/uretim.csv) karşılaştırıldı. Aynı satırdaki yanıtları da tanıyan [yeniden puanlama](08_Results/IP13_1/yeniden_puanlama.csv) özgün ölçümden ayrıdır. |
| [07 · Final deneyi](07_Final_Experiment) | İP13.2 harf ve hibrit hedefleri aynı veri üzerinde karşılaştırır. 7B ile üretilen [2.702 açıklama](08_Results/IP13_2/uretim/adaylar.json) filtreden geçti. Filtre gerekçenin doğruluğunu garanti etmez. |
| [08 · Sonuçlar](08_Results) | İş paketlerine göre kayıtlı ölçümler, ayarlar, tahminler ve doğrulama betiği. |

## Final sonuçları

| Yöntem | Harf | Hibrit | Fark (yüzde puan) |
|---|---:|---:|---:|
| Temel 1.5B | 239/500 (%47,8) | 239/500 (%47,8) | 0 |
| Genel SFT | 264/500 (%52,8) | 277/500 (%55,4) | +2,6 |
| Konuya göre seçilen uzman | 265/500 (%53,0) | 273/500 (%54,6) | +1,6 |
| OPD | 263/500 (%52,6) | 260/500 (%52,0) | −0,6 |
| OPD + CE | 267/500 (%53,4) | 263/500 (%52,6) | −0,8 |

Genel SFT’de hibrit eğitimle 23 yanlış düzeldi, 10 doğru kaybedildi. OPD kollarında benzer bir kazanım gözlenmedi. [Test tablosu](08_Results/IP13_2/test.csv) ve [eşleştirilmiş farklar](08_Results/IP13_2/etki.csv) aynı 500 soruya dayanır. En yüksek test değeri geriye dönük bir gözlemdir. Önceki test kullanımları nedeniyle bulgular keşifsel yorumlanmalıdır.

Depo kökünde Python 3 ile `python 08_Results/verify.py` çalıştırın. Betik [harf](08_Results/IP13_2/harf/test/tahminler.csv) ve [hibrit](08_Results/IP13_2/hibrit/test/tahminler.csv) tahminlerini soru kimliğine göre eşleştirir, doğrulukları ve değişimleri kontrol eder. Pilot ayrıştırmasını tekrarlamak için `python 06_Data_Enrichment/rescore.py` kullanın.

## Önceki deneyleri çalıştırma

- Her Colab defterini temiz oturumda açın. Finalin [ortam kaydı](08_Results/IP13_2/ortam.json) ve [ayarları](08_Results/IP13_2/deney.json) arşivdedir. Colab'ın CUDA uyumlu PyTorch kurulumunu koruyun.
- Eski zincirde önce İP6 ile genel adaptörü (Drive altında CodeMMLU_IP6_v3/SUCCESS.zip), ardından İP7 ve İP7.1 ile uzmanları (IP71_Sonuclar.zip) üretin. İP8.1 uzmanları kontrol eder. İP8.2 erken pilottur. Tekrarlanabilirlik incelemesi için İP8.3 ile devam edin.
- İP8 ve İP9 deneylerinde istenen genel ve uzman ZIP dosyalarını seçin. İP10 için İP6, İP7.1 ve İP9.2 çıktılarını, seçildiyse İP9.1 çıktısını da sağlayın. Bazı defterlerde önceki referans skorları ve veri özeti kontrolleri sabittir. Farklı bir koşuda kontrol durursa veri sürümünü inceleyin.
- Model ağırlıkları, özel Drive kayıtları ve ara adaptör ZIP dosyaları depoya dahil edilmedi. Temel modeller ilk çalıştırmada indirilir. Eski zincir için adaptörleri yeniden üretmek gerekir.
- Bağımsız MathQA ön çalışması için 01_Data_Preparation/MathQA_IP4 içinde ayrı ortamda `pip install -r requirements-ip4.txt`, `python src/prepare_data.py` ve `python tests/validate_data.py` sırasını izleyin.
