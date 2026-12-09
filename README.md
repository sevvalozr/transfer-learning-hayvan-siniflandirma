<div align="center">

# 🐾 Transfer Learning ile Hayvan Türleri Sınıflandırma

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Model](https://img.shields.io/badge/Model-MobileNetV2-2EA44F?style=flat-square)]()
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-%2599.37-brightgreen?style=flat-square)]()

**MobileNetV2** mimarisi ve **Transfer Learning** yöntemi kullanılarak 4 farklı kedi ve köpek ırkını **%99,37** doğrulukla ayırt edebilen görüntü sınıflandırma projesi.

</div>

---

## 📌 Proje Özeti

| Bileşen | Açıklama |
| :--- | :--- |
| **Problem** | 4 Sınıflı Hayvan Türü Sınıflandırma (*Bengal Kedisi, İran Kedisi, Pug Köpeği, Sibirya Kurdu*) |
| **Veri Seti** | [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) — 800 Görsel (640 Eğitim / %80, 160 Test / %20) |
| **Temel Model** | MobileNetV2 (`ImageNet` önceden eğitilmiş ağırlıklar) |
| **Eğitim Ayarları** | 10 Epoch • `Adam (lr=0.001)` • `Sparse Categorical Crossentropy` |
| **Final Sonuç** | **%99,37 Test Doğruluğu** (160 görselde 159 doğru, 1 yanlış tahmin) • **0.0148 Loss** |

---

## 📈 Model Başarı Grafiği (10 Epoch)

```mermaid
xychart-beta
    title "Eğitim ve Test Doğruluk Gelişimi (%)"
    x-axis ["Ep 1", "Ep 2", "Ep 3", "Ep 4", "Ep 5", "Ep 6", "Ep 7", "Ep 8", "Ep 9", "Ep 10"]
    y-axis "Doğruluk (%)" 80 --> 101
    line "Eğitim (Train)" [83.44, 99.37, 99.84, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0]
    line "Test (Validation)" [97.50, 99.37, 99.37, 99.37, 99.37, 99.37, 99.37, 99.37, 99.37, 99.37]
1. Hangi problemi seçtiniz?

Görüntü işleme ve derin öğrenme teknikleri kullanarak farklı hayvan türlerinin/ırklarının otomatik olarak sınıflandırılması problemini seçtim. Uygulamada 4 farklı hayvan sınıfı (Bengal Kedisi, İran Kedisi, Pug Köpeği ve Sibirya Kurdu) birbirinden ayırt edilmiştir.

2. Hangi veri setini kullandınız?

Oxford Üniversitesi Visual Geometry Group tarafından oluşturulan Oxford-IIIT Pet Dataset veri setini kullandım. Seçilen 4 sınıfa ait toplam 800 görsel (her sınıftan 200'er görsel) filtrelenmiş; bu verilerin %80'i (640 görsel) eğitim, %20'si (160 görsel) ise test/doğrulama verisi olarak ayrılmıştır.

3. Hangi hazır modeli kullandınız?

ImageNet veri seti üzerinde önceden eğitilmiş MobileNetV2 evrişimli sinir ağı (CNN) mimarisini temel model olarak kullandım.

4. Neden bu modeli tercih ettiniz?

Derinlik ayrılabilir evrişim (depthwise separable convolution) yapısı sayesinde parametre sayısı düşük, çok hızlı eğitilebilen ve kısıtlı veri setlerinde dahi aşırı öğrenmeye (overfitting) girmeden yüksek genelleme başarısı sunan hafif bir mimari olduğu için MobileNetV2'yi tercih ettim.

5. Modelinizin elde ettiği başarı sonucu nedir?

10 epoch süren eğitim sonucunda model, daha önce hiç görmediği 160 test görselinde %99,37 doğruluk (accuracy) oranına ve 0,0148 kayıp (loss) değerine ulaşmıştır. 160 görselin 159'u doğru, yalnızca 1'i yanlış tahmin edilmiştir.   
GEM_PHOTO_66969AD5-A47F-4D97-B08F-3CE0C94C17F3_L0_001_7DEABEBD-56A5-4C71-B2D1-2EE1B7E6B93A_IMG_8509.heic
+ 1

6. Model hangi örneklerde hata yaptı?

Model test veri setindeki 160 örnek içerisinde yalnızca tek bir görselde hata yapmıştır: Gerçek etiketi İran Kedisi olan açık/gümüş renkli bir kediyi %62,1 güven skoruyla Bengal Kedisi olarak yanlış sınıflandırmıştır. Doğru tahminlerde güven skorları %99,6–%99,9 bandındayken bu görselde skorun düşmesinin nedeni, kedinin klasik basık yüzlü İran kedilerine göre farklı yüz hatlarına (Chinchilla varyasyonu) sahip olması ve arka plan ışığının kürk desenini farklı göstermesidir.   
GEM_PHOTO_DB69F5BE-0EEF-4B59-B3DB-91F04E9DABF9_L0_001_5D9C21E4-B3E5-47D7-96B4-E458B5A81C50_IMG_8511.heic
+ 1

7. Sizce uygulama nasıl geliştirilebilir?

Fine-Tuning: Dondurulan MobileNetV2 katmanlarının son blokları eğitime açılarak düşük öğrenme oranıyla ince ayar yapılabilir.

Veri Artırma (Data Augmentation): Döndürme, yakınlaştırma ve parlaklık değişimi teknikleriyle modelin farklı açı ve ışık koşullarındaki genelleme yeteneği güçlendirilebilir.

Web Arayüzü: Sınıf sayısı genişletilerek Gradio veya Streamlit arayüzü ile kullanıcıların kendi fotoğraflarını yükleyip anlık tahmin alabildiği etkileşimli bir uygulamaya dönüştürülebilir.
