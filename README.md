<div align="center">

# 🐾 Transfer Learning ile Hayvan Türleri Görüntü Sınıflandırma

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-MobileNetV2-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-%2599.37-2EA44F?style=for-the-badge)]()

**ImageNet** üzerinde önceden eğitilmiş **MobileNetV2** mimarisi ve **Transfer Learning (Transfer Öğrenmesi)** yöntemi kullanılarak geliştirilmiş; 4 farklı kedi ve köpek ırkını **%99,37** doğrulukla sınıflandıran uçtan uca derin öğrenme projesi.

</div>

---

## 🏗️ Model Mimarisi ve Veri Akışı

Proje kapsamında ham görüntüler ön işlemeden geçirilerek ağırlıkları dondurulmuş **MobileNetV2** katmanlarına aktarılmış, ardından problemimize özgü sınıflandırma başlığı (*Classification Head*) ile eğitilmiştir.

```mermaid
flowchart LR
    A[🖼️ Giriş Görüntüsü<br/>224x224x3 RGB] --> B[⚙️ Ön İşleme<br/>MobileNetV2 Preprocess<br/>-1 ile +1 Ölçekleme]
    B --> C[🧠 MobileNetV2 Base<br/>ImageNet Ağırlıkları<br/>trainable = False]
    C --> D[📉 GlobalAveragePooling2D<br/>Özellik Vektörü Çıkarımı]
    D --> E[🛡️ Dropout 0.2<br/>Overfitting Önleme]
    E --> F[🎯 Dense Softmax<br/>4 Sınıf Olasılık Çıktısı]
📊 Veri Seti Dağılımı ve Sınıf Yapısı
Oxford-IIIT Pet Dataset içerisinden seçilen 4 farklı hayvan sınıfına ait toplam 800 görsel kullanılmıştır. Veriler dengeli dağılım korunarak %80 Eğitim (640 görsel) ve %20 Test/Doğrulama (160 görsel) olarak ayrılmıştır.

Mermaid
pie title Veri Seti Sınıf ve Bölüm Dağılımı (Toplam 800 Görsel)
    "Bengal Kedisi (160 Eğitim / 40 Test)" : 200
    "İran Kedisi (160 Eğitim / 40 Test)" : 200
    "Pug Köpeği (160 Eğitim / 40 Test)" : 200
    "Sibirya Kurdu (160 Eğitim / 40 Test)" : 200
Sınıf Etiketi	Hayvan Türü	Eğitim Seti (%80)	Test Seti (%20)	Toplam Görsel
Bengal_Kedisi	🐆 Kedi	160	40	200
Iran_Kedisi	🐈 Kedi	160	40	200
Pug_Kopegi	🐶 Köpek	160	40	200
Sibirya_Kurdu	🐺 Köpek	160	40	200
TOPLAM	4 Sınıf	640	160	800
📈 Eğitim Süreci ve Performans Grafikleri
Model 10 Epoch boyunca Adam (learning_rate=0.001) optimizasyon algoritması ve Sparse Categorical Crossentropy kayıp fonksiyonu ile eğitilmiştir. İlk epoch'tan itibaren doğrulama başarısı %97,50 seviyesine çıkmış, 2. epoch itibarıyla %99,37 seviyesinde sabitlenerek aşırı öğrenme (overfitting) olmadan kararlı bir yakınsama sağlamıştır.

Mermaid
xychart-beta
    title "Epoch Bazlı Eğitim ve Test Doğruluk Gelişimi (%)"
    x-axis ["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5", "Epoch 6", "Epoch 7", "Epoch 8", "Epoch 9", "Epoch 10"]
    y-axis "Doğruluk (%)" 80 --> 101
    line "Eğitim Doğruluğu (Train)" [83.44, 99.37, 99.84, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    line "Test Doğruluğu (Val)" [97.50, 99.37, 99.37, 99.37, 99.37, 99.37, 99.37, 99.37, 99.37, 99.37]
Mermaid
xychart-beta
    title "Epoch Bazlı Kayıp (Loss) Düşüş Grafiği"
    x-axis ["Epoch 1", "Epoch 2", "Epoch 3", "Epoch 4", "Epoch 5", "Epoch 6", "Epoch 7", "Epoch 8", "Epoch 9", "Epoch 10"]
    y-axis "Loss Değeri" 0 --> 0.55
    line "Eğitim Kaybı (Train Loss)" [0.4926, 0.0563, 0.0285, 0.0175, 0.0120, 0.0122, 0.0103, 0.0093, 0.0079, 0.0060]
    line "Test Kaybı (Val Loss)" [0.0905, 0.0381, 0.0285, 0.0239, 0.0230, 0.0204, 0.0186, 0.0164, 0.0148, 0.0148]
📋 Detaylı Epoch Metrik Tablosu
Epoch	Eğitim Doğruluğu (accuracy)	Eğitim Kaybı (loss)	Test Doğruluğu (val_accuracy)	Test Kaybı (val_loss)
1	%83,44	0.4926	%97,50	0.0905
2	%99,37	0.0563	%99,37	0.0381
3	%99,84	0.0285	%99,37	0.0285
5	%100,00	0.0120	%99,37	0.0230
8	%100,00	0.0093	%99,37	0.0164
10 (Final)	%100,00	0.0060	%99,37	0.0148
🎯 Test Sonuçları ve Hata Analizi
Modelin eğitim sırasında hiç görmediği 160 test görseli üzerindeki genel tahmin performansı aşağıda özetlenmiştir:

Mermaid
pie title Test Veri Seti Tahmin Başarısı (160 Görsel)
    "Doğru Tahmin (159 Görsel - %99.37)" : 159
    "Yanlış Tahmin (1 Görsel - %0.63)" : 1
✅ Doğru Tahmin Örnekleri: Model; Bengal Kedisi, İran Kedisi, Pug Köpeği ve Sibirya Kurdu sınıflarını %99,6 – %99,9 gibi çok yüksek güven skorlarıyla doğru sınıflandırmıştır.

❌ Yanlış Tahmin Örneği: Toplam 160 test görselinden yalnızca 1 adedinde hata yapılmıştır. Gerçek etiketi İran Kedisi olan açık/gümüş renkli bir kedi, %62,1 güven skoruyla Bengal Kedisi olarak tahmin edilmiştir.

🧠 Ödev Değerlendirme Soruları ve Cevapları
1. Hangi problemi seçtiniz?
Görüntü işleme ve derin öğrenme teknikleri kullanarak farklı hayvan türlerinin/ırklarının otomatik olarak sınıflandırılması problemini seçtim. Uygulamada 4 farklı hayvan sınıfı (Bengal Kedisi, İran Kedisi, Pug Köpeği ve Sibirya Kurdu) birbirinden ayırt edilmiştir.

2. Hangi veri setini kullandınız?
Oxford Üniversitesi Visual Geometry Group tarafından oluşturulan Oxford-IIIT Pet Dataset veri setini kullandım. Veri seti içerisinden seçilen 4 hayvan sınıfına ait toplam 800 görsel (her sınıftan 200'er görsel) filtrelenmiş; bu verilerin %80'i (640 görsel) eğitim, %20'si (160 görsel) ise modelin daha önce hiç görmediği test/doğrulama verisi olarak ayrılmıştır.

3. Hangi hazır modeli kullandınız?
ImageNet veri seti üzerinde milyonlarca görselle önceden eğitilmiş MobileNetV2 evrişimli sinir ağı (CNN) mimarisini temel model (base model) olarak kullandım.

4. Neden bu modeli tercih ettiniz?
Hafif ve Hızlı Mimari: Derinlik ayrılabilir evrişim (depthwise separable convolution) yapısı sayesinde parametre sayısı düşüktür ve Google Colab GPU ortamında saniyeler içinde eğitilebilir.

Yüksek Genelleme Gücü: Kısıtlı veri setlerinde dahi temel evrişim katmanları dondurularak (feature extraction) aşırı öğrenmeye (overfitting) girmeden güçlü görsel öznitelikler çıkarabilmektedir.

5. Modelinizin elde ettiği başarı sonucu nedir?
10 epoch süren eğitim sonucunda model, daha önce hiç görmediği 160 görselden oluşan test veri setinde %99,37 doğruluk (accuracy) oranına ve 0,0148 kayıp (loss) değerine ulaşmıştır. Test setindeki 160 görselin 159'u doğru, yalnızca 1'i yanlış tahmin edilmiştir.

6. Model hangi örneklerde hata yaptı?
Model test veri setindeki 160 örnek içerisinde yalnızca tek bir görselde hata yapmıştır:

Hatalı Örnek: Gerçek etiketi İran Kedisi olan açık renkli/gümüş tonlu bir kediyi %62,1 güven skoruyla Bengal Kedisi olarak yanlış sınıflandırmıştır.

Hata Nedeni: Doğru tahminlerde güven skorları %99,6–%99,9 bandındayken bu görselde skorun %62,1'e düşmesi modelin bu örnekte kararsız kaldığını göstermektedir. Görseldeki kedinin klasik basık yüzlü İran kedilerine kıyasla daha farklı yüz hatlarına (Chinchilla varyasyonu) sahip olması ve arka plan aydınlatmasının kürk desenini farklı göstermesi bu hataya neden olmuştur.

7. Sizce uygulama nasıl geliştirilebilir?
🔧 Fine-Tuning (İnce Ayar): Dondurulan MobileNetV2 katmanlarının son birkaç bloğu eğitime açılarak çok düşük bir öğrenme oranı (learning rate) ile ince ayar yapılabilir.

🔄 Veri Artırma (Data Augmentation): Döndürme, yakınlaştırma, parlaklık değişimi ve yatay çevirme teknikleri uygulanarak modelin farklı açı ve ışık koşullarındaki genelleme yeteneği artırılabilir.

🌐 Etkileşimli Web Arayüzü: Sınıf sayısı genişletilerek Gradio veya Streamlit arayüzü ile kullanıcıların kendi fotoğraflarını yükleyip anlık tahmin alabildiği canlı bir web uygulamasına dönüştürülebilir.

Bu kodu yapıştırıp Commit changes dediğinde GitHub sayfasında hem mimari diyagramın hem pasta grafiklerin hem de epoch bazlı doğruluk/kayıp çizgi grafiklerin otomatik olarak çizilmiş halde görünecektir.   
GEM_PHOTO_66969AD5-A47F-4D97-B08F-3CE0C94C17F3_L0_001_7DEABEBD-56A5-4C71-B2D1-2EE1B7E6B93A_IMG_8509.heic
+ 2
