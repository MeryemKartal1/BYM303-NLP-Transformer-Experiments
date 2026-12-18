# BYM303 – NLP Transformer Model Comparison

**IMDB Movie Review Sentiment Analysis**

---

# English

## 1. Project Overview

This project investigates and compares the performance and resource consumption of three Transformer-based language models on the IMDB Large Movie Review Dataset.

The evaluated models are:

- DistilBERT
- BERT-base
- RoBERTa-base

The main objective is to analyze how training data size affects classification performance, training and inference time, energy consumption, and memory usage.

## 2. Dataset

### Large Movie Review Dataset v1.0

The project uses the IMDB Large Movie Review Dataset, introduced by Maas et al. (2011).

The dataset contains movie reviews with binary sentiment labels:

- Positive
- Negative

The labeled dataset consists of 50,000 reviews, divided into:

- 25,000 training reviews
- 25,000 test reviews

The dataset is balanced, containing 25,000 positive and 25,000 negative reviews.

An additional 50,000 unlabeled reviews are provided for unsupervised learning. These unlabeled reviews are not part of the labeled training and test sets used in this project.

### Dataset Characteristics

- Reviews are stored as individual text files.
- Positive and negative reviews are stored in separate directories.
- Training and test sets contain reviews from different movies.
- Reviews with neutral ratings are excluded from the labeled sets.
- The dataset provides binary sentiment classification labels.

### Dataset Structure

```text
aclImdb/
├── train/
│   ├── pos/
│   ├── neg/
│   └── unsup/
│
├── test/
│   ├── pos/
│   └── neg/
│
├── README
├── imdb.vocab
├── imdbEr.txt
├── train/
└── test/
```

The dataset also includes IMDb review URLs and preprocessed bag-of-words (BoW) features in LIBSVM format.

## 3. Experimental Configuration

Three models were evaluated using three different training data ratios.

| Parameter | Configuration |
|---|---|
| Models | DistilBERT, BERT-base, RoBERTa-base |
| Training data ratios | 20%, 50%, 100% |
| Epochs | 1 |
| Batch size | 16 |
| Maximum sequence length | 256 |
| Learning rate | 2e-5 |
| Repetitions | 5 |
| Total experiments | 45 |

Each model and training data ratio combination was repeated five times to observe variations across runs.

## 4. Evaluation Metrics

The models were evaluated using the following performance and resource consumption metrics:

### Classification Performance
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### Computational Performance
- Training time
- Inference time
- Energy consumption
- RAM usage
- GPU VRAM usage
- GPU utilization

## 5. Project Structure

```text
BYM303_NLP_Proje/
│
├── aclImdb/
├── analysis_results/
├── gpu_logs/
│
├── run_experiments.py
├── analyze_results.py
├── env_info.py
│
├── results.csv
├── baseline_idle.txt
├── hardware_info.txt
├── requirements_freeze.txt
├── log.txt
│
├── README.md
└── .gitignore
```

### Main Files

| File | Description |
|---|---|
| `run_experiments.py` | Executes the model training and evaluation experiments. |
| `analyze_results.py` | Analyzes experimental results and generates reports and visualizations. |
| `env_info.py` | Collects software and environment information. |
| `results.csv` | Contains raw results from all experiments. |
| `gpu_logs/` | Stores GPU monitoring logs. |
| `analysis_results/` | Contains generated charts, tables, Excel results, and PDF reports. |
| `hardware_info.txt` | Contains hardware configuration information. |
| `baseline_idle.txt` | Contains idle system measurements. |
| `requirements_freeze.txt` | Lists installed Python packages and their versions. |
| `log.txt` | Contains experiment execution logs. |

## 6. Installation and Usage

### Requirements

- Python
- pip
- Git

### Clone the Repository

```bash
git clone https://github.com/MeryemKartal1/BYM303-NLP-Transformer-Experiments.git
cd BYM303-NLP-Transformer-Experiments
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements_freeze.txt
```

### Run Experiments

```bash
python run_experiments.py
```

### Analyze Results

```bash
python analyze_results.py
```

The analysis script generates summary tables, visualizations, and reports based on the experimental results.

**Note:** Running the experiment script may require downloading the dataset and pretrained model weights. The dataset is not included in the GitHub repository because of its size.

## 7. Dataset Citation

If you use the IMDB Large Movie Review Dataset, please cite the original ACL 2011 paper:

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies*, 142–150.

```bibtex
@InProceedings{maas-EtAl:2011:ACL-HLT2011,
  author    = {Maas, Andrew L. and Daly, Raymond E. and
               Pham, Peter T. and Huang, Dan and
               Ng, Andrew Y. and Potts, Christopher},
  title     = {Learning Word Vectors for Sentiment Analysis},
  booktitle = {Proceedings of the 49th Annual Meeting
               of the Association for Computational Linguistics:
               Human Language Technologies},
  year      = {2011},
  pages     = {142--150},
  address   = {Portland, Oregon, USA},
  publisher = {Association for Computational Linguistics}
}
```

Original paper: http://www.aclweb.org/anthology/P11-1015

## 8. Notes

All experiments were conducted under the same predefined experimental configuration. Training time, energy consumption, and memory usage may vary depending on hardware specifications and system conditions.

---

# Türkçe

## 1. Proje Hakkında

Bu proje, IMDB Büyük Film Yorumu Veri Seti üzerinde üç farklı Transformer tabanlı dil modelinin performansını ve kaynak tüketimini karşılaştırmayı amaçlamaktadır.

Değerlendirilen modeller:

- DistilBERT
- BERT-base
- RoBERTa-base

Projenin temel amacı, eğitim verisi miktarının sınıflandırma performansı, eğitim ve çıkarım süresi, enerji tüketimi ve bellek kullanımı üzerindeki etkisini incelemektir.

## 2. Veri Seti

### Large Movie Review Dataset v1.0

Projede Maas ve arkadaşları (2011) tarafından tanıtılan IMDB Büyük Film Yorumu Veri Seti kullanılmıştır.

Veri seti, ikili duygu etiketlerine sahip film yorumlarından oluşmaktadır:

- Pozitif
- Negatif

Etiketli veri seti toplam 50.000 yorum içermektedir:

- 25.000 eğitim yorumu
- 25.000 test yorumu

Veri seti dengelidir ve 25.000 pozitif, 25.000 negatif yorum içermektedir.

Denetimsiz öğrenme için ayrıca 50.000 etiketsiz yorum sunulmaktadır. Bu projede kullanılan etiketli eğitim ve test kümelerine etiketsiz yorumlar dahil edilmemiştir.

### Veri Setinin Özellikleri

- Yorumlar ayrı metin dosyalarında saklanmaktadır.
- Pozitif ve negatif yorumlar farklı klasörlerde bulunmaktadır.
- Eğitim ve test kümelerinde farklı filmlere ait yorumlar yer almaktadır.
- Nötr puanlı yorumlar etiketli veri kümelerine dahil edilmemiştir.
- Veri seti ikili duygu sınıflandırması için hazırlanmıştır.

### Veri Seti Klasör Yapısı

```text
aclImdb/
├── train/
│   ├── pos/
│   ├── neg/
│   └── unsup/
│
├── test/
│   ├── pos/
│   └── neg/
│
├── README
├── imdb.vocab
└── imdbEr.txt
```

Veri seti ayrıca IMDb yorum bağlantılarını ve LIBSVM formatında önceden işlenmiş Bag-of-Words (BoW) özelliklerini içermektedir.

## 3. Deneysel Ayarlar

Üç farklı model, üç farklı eğitim verisi oranıyla değerlendirilmiştir.

| Parametre | Kullanılan Değer |
|---|---|
| Modeller | DistilBERT, BERT-base, RoBERTa-base |
| Eğitim verisi oranları | %20, %50, %100 |
| Epoch sayısı | 1 |
| Batch size | 16 |
| Maksimum metin uzunluğu | 256 |
| Öğrenme oranı | 2e-5 |
| Tekrar sayısı | 5 |
| Toplam deney sayısı | 45 |

Her model ve eğitim verisi oranı kombinasyonu, deney sonuçlarındaki değişkenliği gözlemlemek amacıyla beş kez tekrarlanmıştır.

## 4. Değerlendirme Metrikleri

Modeller hem sınıflandırma başarısı hem de kaynak tüketimi açısından değerlendirilmiştir.

### Sınıflandırma Performansı
- Accuracy (Doğruluk)
- Precision (Kesinlik)
- Recall (Duyarlılık)
- F1-score
- ROC-AUC

### Hesaplama Performansı
- Eğitim süresi
- Çıkarım (Inference) süresi
- Enerji tüketimi
- RAM kullanımı
- GPU VRAM kullanımı
- GPU kullanım oranı

## 5. Proje Dosya Yapısı

```text
BYM303_NLP_Proje/
│
├── aclImdb/
├── analysis_results/
├── gpu_logs/
│
├── run_experiments.py
├── analyze_results.py
├── env_info.py
│
├── results.csv
├── baseline_idle.txt
├── hardware_info.txt
├── requirements_freeze.txt
├── log.txt
│
├── README.md
└── .gitignore
```

### Temel Dosyalar

| Dosya | Açıklama |
|---|---|
| `run_experiments.py` | Model eğitim ve değerlendirme deneylerini çalıştırır. |
| `analyze_results.py` | Deney sonuçlarını analiz eder, raporlar ve grafikler oluşturur. |
| `env_info.py` | Yazılım ve çalışma ortamı bilgilerini toplar. |
| `results.csv` | Tüm deneylerin ham sonuçlarını içerir. |
| `gpu_logs/` | GPU izleme kayıtlarını saklar. |
| `analysis_results/` | Oluşturulan grafik, tablo, Excel ve PDF raporlarını içerir. |
| `hardware_info.txt` | Donanım yapılandırması bilgilerini içerir. |
| `baseline_idle.txt` | Bilgisayarın boşta durumundaki ölçümlerini içerir. |
| `requirements_freeze.txt` | Kullanılan Python paketlerini ve sürümlerini listeler. |
| `log.txt` | Deneylerin çalışma kayıtlarını içerir. |

## 6. Kurulum ve Kullanım

### Gereksinimler

- Python
- pip
- Git

### Depoyu Klonlama

```bash
git clone https://github.com/MeryemKartal1/BYM303-NLP-Transformer-Experiments.git
cd BYM303-NLP-Transformer-Experiments
```

### Sanal Ortam Oluşturma

```bash
python -m venv venv
```

Windows PowerShell üzerinde etkinleştirme:

```powershell
.\venv\Scripts\Activate.ps1
```

### Gerekli Paketleri Yükleme

```bash
pip install -r requirements_freeze.txt
```

### Deneyleri Çalıştırma

```bash
python run_experiments.py
```

### Sonuçları Analiz Etme

```bash
python analyze_results.py
```

Analiz kodu, deney sonuçlarını kullanarak özet tablolar, grafikler ve raporlar oluşturur.

**Not:** Deney kodunu çalıştırmak veri setinin ve önceden eğitilmiş model ağırlıklarının indirilmesini gerektirebilir. Veri seti boyutu nedeniyle GitHub deposuna dahil edilmemiştir.

## 7. Veri Seti Kaynak Gösterimi

IMDB Büyük Film Yorumu Veri Seti kullanıldığında, veri setini tanıtan ACL 2011 makalesine atıf yapılmalıdır.

Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y. ve Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. *Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies*, 142–150.

Orijinal makale: http://www.aclweb.org/anthology/P11-1015

## 8. Notlar

Tüm deneyler önceden belirlenmiş aynı deneysel yapılandırma altında gerçekleştirilmiştir. Eğitim süresi, enerji tüketimi ve bellek kullanımı donanım özelliklerine ve sistem koşullarına bağlı olarak değişiklik gösterebilir.