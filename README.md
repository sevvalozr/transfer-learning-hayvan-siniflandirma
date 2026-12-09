<div align="center">

# 🐾 Transfer Learning ile Hayvan Türleri Görüntü Sınıflandırma

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-%2599.37-2EA44F?style=for-the-badge)]()

**MobileNetV2** mimarisi ve **Transfer Learning (Transfer Öğrenmesi)** yöntemi kullanılarak geliştirilmiş, 4 farklı kedi ve köpek ırkını yüksek doğrulukla ayırt edebilen derin öğrenme projesi.

</div>

---

## 📊 Proje Özeti ve Model Performansı

| Özellik | Detay |
| :--- | :--- |
| **Problem Türü** | Çok Sınıflı Görüntü Sınıflandırma (Multi-Class Image Classification) |
| **Sınıflar (4 Sınıf)** | 🐆 Bengal Kedisi • 🐈 İran Kedisi • 🐶 Pug Köpeği • 🐺 Sibirya Kurdu |
| **Veri Seti** | [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Toplam 800 Görsel) |
| **Veri Dağılımı** | 640 Eğitim (%80) — 160 Test / Doğrulama (%20) |
| **Temel Model (Backbone)** | MobileNetV2 (`ImageNet` önceden eğitilmiş ağırlıklar) |
| **Eğitim Süresi** | 10 Epoch (`Adam` Optimizer, `lr=0.001`) |
| **Test Başarısı (Accuracy)** | **%99,37** (160 görselde 159 doğru, 1 yanlış tahmin) |
| **Test Kaybı (Loss)** | **0.0148** |

---

## 🧠 Değerlendirme Soruları ve Analiz

### 1. Hangi problemi seçtiniz?
Görüntü işleme ve derin öğrenme teknikleri kullanarak farklı **hayvan türlerinin/ırklarının otomatik olarak sınıflandırılması** problemini seçtim. Uygulamada 4 farklı hayvan sınıfı (**Bengal Kedisi, İran Kedisi, Pug Köpeği ve Sibirya Kurdu**) birbirinden ayırt edilmiştir.

### 2. Hangi veri setini kullandınız?
Oxford Üniversitesi Visual Geometry Group tarafından oluşturulan **Oxford-IIIT Pet Dataset** veri setini kullandım. Veri seti içerisinden seçilen 4 hayvan sınıfına ait toplam **800 görsel** (her sınıftan 200'er görsel) filtrelenmiş; bu verilerin **%80'i (640 görsel) eğitim**, **%20'si (160 görsel) ise modelin daha önce hiç görmediği test/doğrulama** verisi olarak ayrılmıştır.

### 3. Hangi hazır modeli kullandınız?
ImageNet veri seti üzerinde milyonlarca görselle önceden eğitilmiş **MobileNetV2** evrişimli sinir ağı (CNN) mimarisini temel model olarak kullandım.

### 4. Neden bu modeli tercih ettiniz?
* **Hafif ve Hızlı Mimari:** Derinlik ayrılabilir evrişim (*depthwise separable convolution*) yapısı sayesinde parametre sayısı düşüktür ve GPU üzerinde saniyeler içinde eğitilebilir.
* **Yüksek Genelleme Gücü:** Kısıtlı veri setlerinde dahi temel katmanları dondurularak (*feature extraction*) aşırı öğrenmeye (*overfitting*) girmeden yüksek doğruluk sunar.

### 5. Modelinizin elde ettiği başarı sonucu nedir?
10 epoch süren eğitim sonucunda model, daha önce hiç görmediği 160 görselden oluşan test veri setinde **%99,37 doğruluk (accuracy)** oranına ve **0,0148 kayıp (loss)** değerine ulaşmıştır.

> **Tahmin Dağılımı:** Toplam **160** test görselinin **159'u doğru** (%99,6 – %99,9 güven aralığında), yalnızca **1'i yanlış** tahmin edilmiştir.

### 6. Model hangi örneklerde hata yaptı?
Model test veri setindeki 160 örnek içerisinde yalnızca tek bir görselde hata yapmıştır:
* **Hatalı Örnek:** Gerçek etiketi **İran Kedisi** olan açık renkli/gümüş tonlu bir kedi, **%62,1 güven skoruyla Bengal Kedisi** olarak sınıflandırılmıştır.
* **Hata Nedeni:** Doğru tahminlerde güven skorları %99,6–%99,9 bandındayken bu görselde skorun %62,1'e düşmesi modelin kararsız kaldığını göstermektedir. Görseldeki kedinin klasik basık yüzlü İran kedilerine kıyasla daha farklı yüz hatlarına (*Chinchilla varyasyonu*) sahip olması ve arka plan aydınlatmasının kürk desenini farklı göstermesi bu hataya yol açmıştır.

### 7. Sizce uygulama nasıl geliştirilebilir?
* 🔧 **Fine-Tuning (İnce Ayar):** Dondurulan MobileNetV2 katmanlarının son birkaç bloğu eğitime açılarak çok düşük bir öğrenme oranı (*learning rate*) ile ince ayar yapılabilir.
* 🔄 **Veri Artırma (Data Augmentation):** Döndürme, yakınlaştırma, parlaklık değişimi ve yatay çevirme teknikleri uygulanarak modelin farklı açı ve ışık koşullarındaki genelleme yeteneği artırılabilir.
* 🌐 **Etkileşimli Web Arayüzü:** Sınıf sayısı genişletilerek **Gradio** veya **Streamlit** arayüzü ile kullanıcıların kendi fotoğraflarını yükleyip anlık tahmin alabildiği canlı bir uygulamaya dönüştürülebilir.

---

<div align="center">
  <sub>Google Colab & TensorFlow ile geliştirilmiştir • Şevval Özer</sub>
</div>
