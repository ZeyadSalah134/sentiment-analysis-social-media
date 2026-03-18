# 🧠 Sentiment Analysis on Social Media Data

A complete NLP pipeline for classifying social media posts as **Positive**, **Negative**, or **Neutral** using machine learning.

---

## 📌 Project Overview

This project performs **sentiment analysis** on a dataset of social media posts using:
- Custom text **preprocessing** (lowercasing, stopword removal, regex cleaning)
- **TF-IDF** vectorisation with unigrams + bigrams
- Four ML classifiers: **Logistic Regression, Naïve Bayes, Linear SVM, Random Forest**
- **Cross-validation**, confusion matrices, and per-class F1 comparisons
- Rich **visualisations** for EDA and model evaluation

---

## 📁 Project Structure

```
sentiment_analysis/
├── data/
│   ├── generate_dataset.py      # Generates synthetic social media posts
│   └── social_media_posts.csv  # Dataset (75 labelled posts)
├── outputs/
│   ├── eda_visualizations.png   # EDA charts
│   ├── model_results.png        # Model comparison + confusion matrix
│   ├── per_class_f1.png         # Per-class F1 heatmap
│   └── top_words_per_class.png  # Top TF-IDF words per sentiment
├── sentiment_analysis.py        # Main analysis script
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/sentiment-analysis-social-media.git
cd sentiment-analysis-social-media
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate the Dataset
```bash
python data/generate_dataset.py
```

### 4. Run the Full Pipeline
```bash
python sentiment_analysis.py
```

---

## 📊 Dataset

| Field | Description |
|---|---|
| `id` | Unique post identifier |
| `text` | Raw social media post text |
| `platform` | Twitter / Instagram / Facebook / Reddit / LinkedIn |
| `likes` | Number of likes |
| `shares` | Number of shares |
| `sentiment` | Ground truth label: positive / negative / neutral |
| `sentiment_score` | Numeric score (-1.0 to 1.0) |

75 balanced posts (25 per class) across 5 platforms.

---

## 🛠️ NLP Pipeline

### Text Preprocessing
1. Lowercase conversion
2. URL and mention removal (`http://…`, `@user`, `#hashtag`)
3. Punctuation and emoji stripping
4. Number removal
5. Custom stopword filtering
6. Short token filtering (len ≤ 2)

### Feature Extraction
- **TF-IDF Vectoriser** with `ngram_range=(1,2)`, `max_features=5000`, `sublinear_tf=True`

### Models Trained
| Model | Test Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | 0.733 | 0.716 |
| Naïve Bayes | **0.800** | **0.780** |
| Linear SVM | 0.733 | 0.716 |
| Random Forest | 0.600 | 0.603 |

✅ **Best Model: Naïve Bayes** (F1 = 0.780)

---

## 📈 Visualisations

| Output | Description |
|---|---|
| `eda_visualizations.png` | Distribution, platform breakdown, word counts, top words |
| `model_results.png` | Bar chart comparison + confusion matrix |
| `per_class_f1.png` | F1 heatmap: all models × all classes |
| `top_words_per_class.png` | Top predictive words per sentiment |

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
```

---

## 🏷️ Tags

`NLP` `Sentiment Analysis` `Machine Learning` `TF-IDF` `Social Media` `Python` `Scikit-learn` `Text Classification`

---

## 📄 License

MIT License — free to use and modify.
