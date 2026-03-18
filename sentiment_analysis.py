"""
============================================================
 SENTIMENT ANALYSIS ON SOCIAL MEDIA DATA
 Techniques: NLP preprocessing, TF-IDF, ML classifiers
 Models: Logistic Regression, Naive Bayes, SVM, Random Forest
============================================================
"""

import pandas as pd
import numpy as np
import re
import os
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, roc_auc_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

# ── Colour palette ──────────────────────────────────────────
COLORS = {
    "positive": "#2ecc71",
    "neutral":  "#3498db",
    "negative": "#e74c3c",
    "accent":   "#9b59b6",
    "bg":       "#f8f9fa",
}

os.makedirs("outputs", exist_ok=True)
print("=" * 60)
print("  SENTIMENT ANALYSIS ON SOCIAL MEDIA DATA")
print("=" * 60)


# ── 1. LOAD DATA ─────────────────────────────────────────────
print("\n[1/6]  Loading dataset …")
df = pd.read_csv("data/social_media_posts.csv")
print(f"  Total records : {len(df)}")
print(f"  Columns       : {list(df.columns)}")
print("\n  Class distribution:")
print(df["sentiment"].value_counts().to_string())


# ── 2. TEXT PREPROCESSING ────────────────────────────────────
print("\n[2/6]  Preprocessing text …")

STOPWORDS = {
    "i","me","my","myself","we","our","ours","ourselves","you","your","yours",
    "yourself","yourselves","he","him","his","himself","she","her","hers",
    "herself","it","its","itself","they","them","their","theirs","themselves",
    "what","which","who","whom","this","that","these","those","am","is","are",
    "was","were","be","been","being","have","has","had","having","do","does",
    "did","doing","a","an","the","and","but","if","or","because","as","until",
    "while","of","at","by","for","with","about","against","between","into",
    "through","during","before","after","above","below","to","from","up",
    "down","in","out","on","off","over","under","again","further","then",
    "once","here","there","when","where","why","how","all","both","each",
    "few","more","most","other","some","such","no","nor","not","only","own",
    "same","so","than","too","very","s","t","can","will","just","don","should",
    "now","d","ll","m","o","re","ve","y","ain","ma","hasn","hadn","haven",
}

def preprocess(text: str) -> str:
    """Lower-case, remove noise, strip stopwords, return cleaned string."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # URLs
    text = re.sub(r"@\w+|#\w+", " ", text)                # mentions / hashtags
    text = re.sub(r"[^\w\s']", " ", text)                  # punctuation / emoji
    text = re.sub(r"'s\b", " ", text)                      # possessives
    text = re.sub(r"\d+", " ", text)                       # numbers
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    return " ".join(tokens)

df["clean_text"] = df["text"].apply(preprocess)
df["word_count"]  = df["clean_text"].apply(lambda x: len(x.split()))
df["char_count"]  = df["clean_text"].apply(len)

print(f"  Sample original : {df['text'].iloc[0][:80]}…")
print(f"  Sample cleaned  : {df['clean_text'].iloc[0][:80]}…")


# ── 3. EXPLORATORY DATA ANALYSIS ─────────────────────────────
print("\n[3/6]  Generating EDA visualisations …")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.patch.set_facecolor(COLORS["bg"])
fig.suptitle("Sentiment Analysis — Exploratory Data Analysis",
             fontsize=18, fontweight="bold", y=1.01)

# 3-a  Sentiment distribution (bar)
ax = axes[0, 0]
vc = df["sentiment"].value_counts()
bars = ax.bar(vc.index, vc.values,
              color=[COLORS[s] for s in vc.index],
              edgecolor="white", linewidth=1.5, width=0.55)
ax.set_title("Sentiment Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Count")
ax.set_facecolor(COLORS["bg"])
for bar, val in zip(bars, vc.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            str(val), ha="center", va="bottom", fontweight="bold")

# 3-b  Pie chart
ax = axes[0, 1]
ax.pie(vc.values, labels=vc.index, autopct="%1.1f%%",
       colors=[COLORS[s] for s in vc.index],
       startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2))
ax.set_title("Sentiment Share", fontsize=13, fontweight="bold")

# 3-c  Word count distribution by sentiment
ax = axes[0, 2]
for sentiment in ["positive", "negative", "neutral"]:
    subset = df[df["sentiment"] == sentiment]["word_count"]
    ax.hist(subset, bins=15, alpha=0.6,
            color=COLORS[sentiment], label=sentiment, edgecolor="white")
ax.set_title("Word Count Distribution", fontsize=13, fontweight="bold")
ax.set_xlabel("Word Count"); ax.set_ylabel("Frequency")
ax.legend(); ax.set_facecolor(COLORS["bg"])

# 3-d  Posts per platform
ax = axes[1, 0]
platform_sentiment = df.groupby(["platform", "sentiment"]).size().unstack(fill_value=0)
platform_sentiment.plot(kind="bar", ax=ax, width=0.7,
                        color=[COLORS["positive"], COLORS["negative"], COLORS["neutral"]],
                        edgecolor="white")
ax.set_title("Posts per Platform by Sentiment", fontsize=13, fontweight="bold")
ax.set_xlabel("Platform"); ax.set_ylabel("Count")
ax.legend(title="Sentiment")
ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
ax.set_facecolor(COLORS["bg"])

# 3-e  Average likes by sentiment
ax = axes[1, 1]
avg_likes = df.groupby("sentiment")["likes"].mean()
bars = ax.bar(avg_likes.index, avg_likes.values,
              color=[COLORS[s] for s in avg_likes.index],
              edgecolor="white", linewidth=1.5, width=0.55)
ax.set_title("Average Likes by Sentiment", fontsize=13, fontweight="bold")
ax.set_xlabel("Sentiment"); ax.set_ylabel("Avg. Likes")
ax.set_facecolor(COLORS["bg"])
for bar, val in zip(bars, avg_likes.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f"{val:.0f}", ha="center", va="bottom", fontweight="bold")

# 3-f  Top 20 words (all classes)
ax = axes[1, 2]
all_words = " ".join(df["clean_text"]).split()
word_freq = Counter(all_words).most_common(20)
words, freqs = zip(*word_freq)
ax.barh(words[::-1], freqs[::-1], color=COLORS["accent"], edgecolor="white")
ax.set_title("Top 20 Most Frequent Words", fontsize=13, fontweight="bold")
ax.set_xlabel("Frequency"); ax.set_facecolor(COLORS["bg"])

plt.tight_layout()
plt.savefig("outputs/eda_visualizations.png", dpi=150, bbox_inches="tight",
            facecolor=COLORS["bg"])
plt.close()
print("  Saved → outputs/eda_visualizations.png")


# ── 4. FEATURE ENGINEERING & TRAIN / TEST SPLIT ──────────────
print("\n[4/6]  Feature engineering …")

le = LabelEncoder()
df["label"] = le.fit_transform(df["sentiment"])    # neg=0, neu=1, pos=2

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train : {len(X_train)} | Test : {len(X_test)}")


# ── 5. MODEL TRAINING & EVALUATION ───────────────────────────
print("\n[5/6]  Training & evaluating models …")

models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("clf",   LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ]),
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
        ("clf",   MultinomialNB(alpha=0.5)),
    ]),
    "Linear SVM": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)),
        ("clf",   LinearSVC(max_iter=2000, C=0.8, random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)),
        ("clf",   RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ]),
}

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, pipeline in models.items():
    pipeline.fit(X_train, y_train)
    y_pred   = pipeline.predict(X_test)
    acc      = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred, average="weighted")
    cv_scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy")

    results[name] = {
        "accuracy":  acc,
        "f1_score":  f1,
        "cv_mean":   cv_scores.mean(),
        "cv_std":    cv_scores.std(),
        "y_pred":    y_pred,
        "pipeline":  pipeline,
    }
    print(f"  {name:<22}  acc={acc:.3f}  f1={f1:.3f}  cv={cv_scores.mean():.3f}±{cv_scores.std():.3f}")

# Best model
best_name = max(results, key=lambda k: results[k]["f1_score"])
best      = results[best_name]
print(f"\n  ✅ Best model: {best_name}  (F1 = {best['f1_score']:.3f})")


# ── 6. RESULTS VISUALISATION ─────────────────────────────────
print("\n[6/6]  Generating results visualisations …")

# --- 6-a  Model comparison bar chart ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor(COLORS["bg"])
fig.suptitle("Model Comparison — Sentiment Classification",
             fontsize=15, fontweight="bold")

names   = list(results.keys())
accs    = [results[n]["accuracy"] for n in names]
f1s     = [results[n]["f1_score"] for n in names]
cv_means = [results[n]["cv_mean"] for n in names]
cv_stds  = [results[n]["cv_std"]  for n in names]

x = np.arange(len(names))
w = 0.28
palette = ["#3498db", "#2ecc71", "#e74c3c"]

ax = axes[0]
b1 = ax.bar(x - w, accs,    w, label="Test Accuracy", color=palette[0], edgecolor="white")
b2 = ax.bar(x,     f1s,     w, label="F1 Score",      color=palette[1], edgecolor="white")
b3 = ax.bar(x + w, cv_means, w, label="CV Accuracy",  color=palette[2], edgecolor="white",
            yerr=cv_stds, capsize=4)
ax.set_title("Accuracy / F1 / CV Score", fontsize=12, fontweight="bold")
ax.set_ylabel("Score"); ax.set_ylim(0, 1.12)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right")
ax.legend(); ax.set_facecolor(COLORS["bg"])
for bars in (b1, b2, b3):
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", va="bottom", fontsize=8)

# --- 6-b  Confusion matrix of best model ---
ax = axes[1]
cm = confusion_matrix(y_test, best["y_pred"])
class_names = le.classes_
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=class_names, yticklabels=class_names,
            linewidths=0.5, linecolor="white", cbar=False)
ax.set_title(f"Confusion Matrix — {best_name}", fontsize=12, fontweight="bold")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("outputs/model_results.png", dpi=150, bbox_inches="tight",
            facecolor=COLORS["bg"])
plt.close()
print("  Saved → outputs/model_results.png")

# --- 6-c  Per-class F1 heatmap across models ---
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(COLORS["bg"])
matrix_data = []
for name in names:
    report = classification_report(y_test, results[name]["y_pred"],
                                   target_names=le.classes_, output_dict=True)
    matrix_data.append([report[c]["f1-score"] for c in le.classes_])

heatmap_df = pd.DataFrame(matrix_data, index=names, columns=le.classes_)
sns.heatmap(heatmap_df, annot=True, fmt=".3f", cmap="YlOrRd", ax=ax,
            linewidths=0.5, linecolor="white", vmin=0.5, vmax=1.0)
ax.set_title("Per-Class F1 Score by Model", fontsize=14, fontweight="bold")
ax.set_xlabel("Sentiment Class"); ax.set_ylabel("Model")
plt.tight_layout()
plt.savefig("outputs/per_class_f1.png", dpi=150, bbox_inches="tight",
            facecolor=COLORS["bg"])
plt.close()
print("  Saved → outputs/per_class_f1.png")

# --- 6-d  TF-IDF top words per class ---
fig, axes = plt.subplots(1, 3, figsize=(18, 7))
fig.patch.set_facecolor(COLORS["bg"])
fig.suptitle(f"Top TF-IDF Words per Sentiment Class\n({best_name})",
             fontsize=14, fontweight="bold")

best_tfidf = best["pipeline"].named_steps["tfidf"]
feature_names = np.array(best_tfidf.get_feature_names_out())

clf_step = best["pipeline"].named_steps["clf"]
if hasattr(clf_step, "coef_"):
    coefs = clf_step.coef_
    for i, (sentiment, color) in enumerate(
            zip(le.classes_, [COLORS["negative"], COLORS["neutral"], COLORS["positive"]])):
        ax = axes[i]
        coef = coefs[i] if coefs.ndim > 1 else coefs[0]
        top_idx = np.argsort(coef)[-20:][::-1]
        top_words = feature_names[top_idx]
        top_vals  = coef[top_idx]
        ax.barh(top_words[::-1], top_vals[::-1], color=color, edgecolor="white")
        ax.set_title(f"Top Words — {sentiment.capitalize()}", fontweight="bold")
        ax.set_xlabel("Coefficient")
        ax.set_facecolor(COLORS["bg"])
else:
    # Fallback: frequency-based top words
    for i, (sentiment, color) in enumerate(
            zip(le.classes_, [COLORS["negative"], COLORS["neutral"], COLORS["positive"]])):
        ax = axes[i]
        subset = df[df["sentiment"] == sentiment]["clean_text"]
        words  = " ".join(subset).split()
        top20  = Counter(words).most_common(20)
        w, f   = zip(*top20)
        ax.barh(list(w)[::-1], list(f)[::-1], color=color, edgecolor="white")
        ax.set_title(f"Top Words — {sentiment.capitalize()}", fontweight="bold")
        ax.set_xlabel("Frequency"); ax.set_facecolor(COLORS["bg"])

plt.tight_layout()
plt.savefig("outputs/top_words_per_class.png", dpi=150, bbox_inches="tight",
            facecolor=COLORS["bg"])
plt.close()
print("  Saved → outputs/top_words_per_class.png")


# ── PRINT FINAL REPORT ───────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL CLASSIFICATION REPORT — " + best_name)
print("=" * 60)
print(classification_report(y_test, best["y_pred"], target_names=le.classes_))

print("=" * 60)
print("  ALL OUTPUTS SAVED TO: outputs/")
print("=" * 60)
