"""
Akademik ML Pipeline -- TF-IDF + RF + SVM
==========================================
Girdiler : backend/egitim_verisi.csv  (Metin | Etiket | Kaynak)
Ciktilar :
  - Terminal: classification_report (3 model)
  - PNG    : results/cm_rf_binary.png
             results/cm_svm_binary.png
             results/cm_svm_3class.png
  - Pkl    : models/tfidf_vectorizer.pkl  (3-sinif SVM icin)
             models/svm_sentiment.pkl
"""

import sys
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless -- pencere acma
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).parent))
from services.nlp_pipeline import process_text

BACKEND    = Path(__file__).parent
DATA_CSV   = BACKEND / "egitim_verisi.csv"
RESULTS    = BACKEND.parent / "results"
MODELS_DIR = BACKEND / "models"
RESULTS.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

SEP  = "=" * 66
SEP2 = "-" * 66


# ── yardimci fonksiyonlar ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> list[str]:
    out = []
    for text in tqdm(df["Metin"], desc="  NLP", leave=False):
        out.append(process_text(str(text))["cleaned_text"])
    return out


def vectorize_and_split(df: pd.DataFrame, random_state: int = 42):
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X = vec.fit_transform(df["Temiz_Metin"])
    y = df["Etiket"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    return vec, X_tr, X_te, y_tr, y_te


def save_confusion_matrix(y_true, y_pred, labels_tr, labels_en, title, filename):
    cm = confusion_matrix(y_true, y_pred, labels=labels_tr)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels_en, yticklabels=labels_en, ax=ax
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    plt.tight_layout()
    out_path = RESULTS / filename
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Kaydedildi : {out_path}")


# ── veri yukle ────────────────────────────────────────────────────────

if not DATA_CSV.exists():
    print(f"[HATA] {DATA_CSV} bulunamadi.")
    print("Once 'python veri_hazirla.py' calistirin.")
    sys.exit(1)

df_all = pd.read_csv(DATA_CSV, encoding="utf-8-sig")
df_all = df_all.dropna(subset=["Metin", "Etiket"])
df_all = df_all[df_all["Metin"].str.strip() != ""].reset_index(drop=True)

df_hf = df_all[df_all["Kaynak"] == "HUGGINGFACE_TR_PRODUCT"].copy().reset_index(drop=True)

print(SEP)
print("  AKADEMIK ML PIPELINE  --  TF-IDF + RF + SVM")
print(SEP)
print(f"\nHuggingFace binary dataset : {len(df_hf)} ornek")
print(f"  {df_hf['Etiket'].value_counts().to_dict()}")
print(f"\nHibrit 3-sinif dataset     : {len(df_all)} ornek")
print(f"  {df_all['Etiket'].value_counts().to_dict()}")

# ── NLP on isleme ─────────────────────────────────────────────────────

print(f"\n{SEP2}")
print("  NLP on isleme (suffix-stripping lemmatizer + stopword removal)")
print(SEP2)

print("HuggingFace verisi isleniyor...")
df_hf["Temiz_Metin"] = preprocess(df_hf)

print("Hibrit veri seti isleniyor...")
df_all["Temiz_Metin"] = preprocess(df_all)

# ── TF-IDF + split ────────────────────────────────────────────────────

vec_bin, X_tr_b, X_te_b, y_tr_b, y_te_b = vectorize_and_split(df_hf)
vec_3c,  X_tr_3, X_te_3, y_tr_3, y_te_3 = vectorize_and_split(df_all)

print(f"\nBinary split  -- Train: {X_tr_b.shape[0]}  Test: {X_te_b.shape[0]}  Features: {X_tr_b.shape[1]}")
print(f"3-Class split -- Train: {X_tr_3.shape[0]}  Test: {X_te_3.shape[0]}  Features: {X_tr_3.shape[1]}")


# ═════════════════════════════════════════════════════════════════════
# MODEL 1 -- Random Forest  |  Binary  |  1400 ornek
# ═════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("  MODEL 1 -- Random Forest  |  Binary  |  1400 ornek  |  80/20")
print(SEP)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_tr_b, y_tr_b)
y_pred_rf = rf.predict(X_te_b)

report_rf = classification_report(
    y_te_b, y_pred_rf,
    labels=["Negatif", "Pozitif"],
    target_names=["Negative", "Positive"],
    zero_division=0,
)
print(report_rf)

save_confusion_matrix(
    y_te_b, y_pred_rf,
    labels_tr=["Negatif", "Pozitif"],
    labels_en=["Negative", "Positive"],
    title="Random Forest — Binary Confusion Matrix",
    filename="cm_rf_binary.png",
)


# ═════════════════════════════════════════════════════════════════════
# MODEL 2 -- SVM (LinearSVC)  |  Binary  |  1400 ornek
# ═════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("  MODEL 2 -- SVM (LinearSVC)  |  Binary  |  1400 ornek  |  80/20")
print(SEP)

svm_bin = LinearSVC(C=1.0, max_iter=2000, random_state=42)
svm_bin.fit(X_tr_b, y_tr_b)
y_pred_svm_bin = svm_bin.predict(X_te_b)

report_svm_bin = classification_report(
    y_te_b, y_pred_svm_bin,
    labels=["Negatif", "Pozitif"],
    target_names=["Negative", "Positive"],
    zero_division=0,
)
print(report_svm_bin)

save_confusion_matrix(
    y_te_b, y_pred_svm_bin,
    labels_tr=["Negatif", "Pozitif"],
    labels_en=["Negative", "Positive"],
    title="SVM (LinearSVC) — Binary Confusion Matrix",
    filename="cm_svm_binary.png",
)


# ═════════════════════════════════════════════════════════════════════
# MODEL 3 -- SVM (LinearSVC)  |  3-Class  |  3745 ornek
# ═════════════════════════════════════════════════════════════════════

print(f"\n{SEP}")
print("  MODEL 3 -- SVM (LinearSVC)  |  3-Class  |  3745 ornek  |  80/20")
print(SEP)

svm_3c = LinearSVC(C=1.0, max_iter=2000, random_state=42)
svm_3c.fit(X_tr_3, y_tr_3)
y_pred_svm_3c = svm_3c.predict(X_te_3)

report_svm_3c = classification_report(
    y_te_3, y_pred_svm_3c,
    labels=["Negatif", "Notr", "Pozitif"],
    target_names=["Negative", "Neutral", "Positive"],
    zero_division=0,
)
print(report_svm_3c)

save_confusion_matrix(
    y_te_3, y_pred_svm_3c,
    labels_tr=["Negatif", "Notr", "Pozitif"],
    labels_en=["Negative", "Neutral", "Positive"],
    title="SVM (LinearSVC) — 3-Class Confusion Matrix",
    filename="cm_svm_3class.png",
)


# ── en iyi modeli kaydet (3-sinif SVM -- production fallback) ─────────

joblib.dump(vec_3c, MODELS_DIR / "tfidf_vectorizer.pkl")
joblib.dump(svm_3c, MODELS_DIR / "svm_sentiment.pkl")
print(f"\nModeller guncellendi: {MODELS_DIR}")

# ── ozet ─────────────────────────────────────────────────────────────

print(f"\n{SEP}")
print("  OZET KARSILASTIRMA")
print(SEP)
print(f"  {'Model':<36} {'Accuracy':>10}")
print(f"  {'-'*36} {'-'*10}")

from sklearn.metrics import accuracy_score
rows = [
    ("RF Binary (1400 ornek, 2-sinif)",        y_te_b, y_pred_rf),
    ("SVM Binary (1400 ornek, 2-sinif)",        y_te_b, y_pred_svm_bin),
    ("SVM 3-Class (3745 ornek, 3-sinif)",       y_te_3, y_pred_svm_3c),
]
for label, yt, yp in rows:
    acc = accuracy_score(yt, yp)
    print(f"  {label:<36} {acc*100:>9.2f}%")

print(SEP)
print(f"\nGorseller : {RESULTS}")
print("TAMAMLANDI.")
