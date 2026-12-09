# transfer-learning-hayvan-siniflandirma
# Transfer Learning ile Hayvan Türleri Görüntü Sınıflandırma

Bu proje, **Transfer Learning (Transfer Öğrenmesi)** yöntemi ve önceden eğitilmiş **MobileNetV2** derin öğrenme mimarisi kullanılarak geliştirilmiş bir görüntü sınıflandırma uygulamasıdır.

---

## Proje Özeti ve Kullanılan Teknolojiler

* **Geliştirme Ortamı:** Google Colab (Python, TensorFlow / Keras)
* **Temel Model (Base Model):** MobileNetV2 (`imagenet` ağırlıkları)
* **Veri Seti:** [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (4 Sınıf: Bengal Kedisi, İran Kedisi, Pug Köpeği, Sibirya Kurdu)
* **Toplam Veri Sayısı:** 800 Görsel (640 Eğitim / %80 — 160 Test / %20)
* **Test Doğruluk Oranı (Accuracy):** **%99,37** (160 görselde 159 doğru, 1 yanlış tahmin)

---

## Değerlendirme Soruları ve Cevapları

### 1. Hangi problemi seçtiniz?
Görüntü işleme ve derin öğrenme teknikleri kullanarak farklı **hayvan türlerinin/ırklarının otomatik olarak sınıflandırılması** problemini seçtim. Uygulamada 4 farklı hayvan sınıfı (**Bengal Kedisi, İran Kedisi, Pug Köpeği ve Sibirya Kurdu**) birbirinden ayırt edilmiştir.

### 2. Hangi veri setini kullandınız?
Oxford Üniversitesi Visual Geometry Group tarafından oluşturulan **Oxford-IIIT Pet Dataset** veri setini kullandım. Veri seti içerisinden seçilen 4 hayvan sınıfına ait toplam **800 görsel** (her sınıftan 200'er görsel) filtrelenmiş; bu verilerin **%80'i (640 görsel) eğitim**, **%20'si (160 görsel) ise modelin daha önce hiç görmediği test/doğrulama** verisi olarak ayrılmıştır.

### 3. Hangi hazır modeli kullandınız?
ImageNet veri seti üzerinde milyonlarca görselle önceden eğitilmiş **MobileNetV2** evrişimli sinir ağı (CNN) mimarisini temel model olarak kullandım.

### 4. Neden bu modeli tercih ettiniz?
MobileNetV2, derinlik ayrılabilir evrişim (depthwise separable convolution) mimarisi sayesinde parametre sayısı düşük, çok hızlı eğitilebilen ve yüksek doğruluk sunan hafif bir modeldir. Donanım kaynaklarını verimli kullanması ve 4 sınıflı bu görüntü sınıflandırma probleminde aşırı öğrenmeye (overfitting) girmeden güçlü özellik çıkarımı (feature extraction) yapabilmesi nedeniyle bu modeli tercih ettim.

### 5. Modelinizin elde ettiği başarı sonucu nedir?
10 epoch süren eğitim sonucunda model, daha önce hiç görmediği 160 görselden oluşan test veri setinde **%99,37 doğruluk (accuracy)** oranına ve **0,0148 kayıp (loss)** değerine ulaşmıştır. Test setindeki 160 görselin **159'u doğru**, yalnızca **1'i yanlış** tahmin edilmiştir.

### 6. Model hangi örneklerde hata yaptı?
Model test veri setindeki 160 örnek içerisinde yalnızca tek bir görselde hata yapmıştır. Gerçek etiketi **İran Kedisi** olan açık renkli/gümüş tonlu bir kediyi **%62,1 güven skoruyla Bengal Kedisi** olarak yanlış sınıflandırmıştır. Doğru tahminlerde güven skorları %99,6–%99,9 bandındayken bu görselde skorun %62,1'e düşmesi, modelin bu örnekte kararsız kaldığını göstermektedir. Bu hatanın temel nedeni, görseldeki kedinin klasik basık yüzlü İran kedilerine kıyasla daha farklı yüz hatlarına (Chinchilla varyasyonu) sahip olması ve çekim açısı/arka plan aydınlatmasının kürk desenini farklı göstermesidir.

### 7. Sizce uygulama nasıl geliştirilebilir?
* **Fine-Tuning (İnce Ayar):** Dondurulan MobileNetV2 katmanlarının son birkaç bloğu eğitime açılarak çok düşük bir öğrenme oranı (learning rate) ile ince ayar yapılabilir.
* **Veri Artırma (Data Augmentation):** Döndürme, yakınlaştırma, parlaklık değişimi ve yatay çevirme teknikleri uygulanarak modelin farklı açı ve ışık koşullarındaki genelleme yeteneği artırılabilir.
* **Sınıf Çeşitliliği ve Arayüz:** Sınıf sayısı artırılarak daha fazla hayvan türü eklenebilir ve uygulama **Gradio** veya **Streamlit** arayüzü ile kullanıcıların kendi fotoğraflarını yükleyip anlık tahmin alabildiği etkileşimli bir web uygulamasına dönüştürülebilir.
