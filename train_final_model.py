import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# GANTI MODEL INI SESUAI HASIL TERBAIK DARI STEP SEBELUMNYA
# Pilihan: MultinomialNB, LogisticRegression, SVC, RandomForestClassifier, DecisionTreeClassifier
from sklearn.svm import SVC  # Contoh: menggunakan SVM

# ========================================
# 1. LOAD DATA
# ========================================
print("="*60)
print("TRAINING MODEL FINAL UNTUK DEPLOYMENT")
print("="*60)

df = pd.read_csv('tokopedia_cleaned.csv')
print(f"✅ Data dimuat: {len(df)} baris")

X = df['review_clean']
y = df['sentiment']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\n📊 Data Training: {len(X_train)}")
print(f"📊 Data Testing : {len(X_test)}")

# ========================================
# 2. BUILD PIPELINE
# ========================================
print("\n" + "="*60)
print("MEMBANGUN PIPELINE MODEL")
print("="*60)

# SESUAIKAN MODEL BERDASARKAN HASIL PERBANDINGAN
# Contoh menggunakan SVM (ganti jika model lain lebih baik)

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        lowercase=True
    )),
    ('classifier', SVC(
        kernel='linear',
        C=1.0,
        probability=True,
        class_weight='balanced',
        random_state=42
    ))
])

print("✅ Pipeline dibuat:")
print(f"   - Vectorizer: TF-IDF")
print(f"   - Classifier: SVM (Linear Kernel)")

# ========================================
# 3. TRAINING MODEL
# ========================================
print("\n" + "="*60)
print("🔄 TRAINING MODEL...")
print("="*60)

pipeline.fit(X_train, y_train)

print("✅ Training selesai!")

# ========================================
# 4. EVALUASI MODEL
# ========================================
print("\n" + "="*60)
print("EVALUASI MODEL")
print("="*60)

# Prediction
y_pred = pipeline.predict(X_test)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Visualisasi Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=pipeline.classes_,
            yticklabels=pipeline.classes_,
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - Model Final', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12, fontweight='bold')
plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix_final.png', dpi=300, bbox_inches='tight')
print("\n✅ Confusion matrix disimpan: confusion_matrix_final.png")
plt.show()

# ========================================
# 5. TEST PREDIKSI MANUAL
# ========================================
print("\n" + "="*60)
print("TEST PREDIKSI MANUAL")
print("="*60)

# Contoh review untuk testing
test_reviews = [
    "Barang sangat bagus, pengiriman cepat, packing rapi, recommended!",
    "Barang biasa saja, tidak ada yang istimewa",
    "Kecewa! Barang tidak sesuai deskripsi, pengiriman lama, jelek!",
    "Produk original, seller responsif, terima kasih",
    "Mengecewakan, kualitas buruk, tidak recommended"
]

print("\nHasil Prediksi:")
for i, review in enumerate(test_reviews, 1):
    prediction = pipeline.predict([review])[0]
    probability = pipeline.predict_proba([review]).max()
    
    print(f"\n[Test {i}]")
    print(f"Review    : {review}")
    print(f"Prediksi  : {prediction}")
    print(f"Confidence: {probability:.4f} ({probability*100:.2f}%)")

# ========================================
# 6. SIMPAN MODEL
# ========================================
print("\n" + "="*60)
print("MENYIMPAN MODEL UNTUK DEPLOYMENT")
print("="*60)

# Simpan model
model_filename = 'sentiment_model.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(pipeline, f)

print(f"✅ Model disimpan: {model_filename}")

# Test load model
print("\n🔍 Testing load model...")
with open(model_filename, 'rb') as f:
    loaded_model = pickle.load(f)

test_text = "Produk mantap, pengiriman cepat sekali!"
test_pred = loaded_model.predict([test_text])[0]
print(f"✅ Model berhasil di-load!")
print(f"   Test: '{test_text}'")
print(f"   Prediksi: {test_pred}")

# ========================================
# 7. INFORMASI MODEL
# ========================================
print("\n" + "="*60)
print("INFORMASI MODEL")
print("="*60)

print(f"\n📦 File Model     : {model_filename}")
print(f"📏 Ukuran File    : {round(pd.Series([model_filename]).apply(lambda x: pd.io.common.file_exists(x)).sum(), 2)} KB")
print(f"🎯 Classes        : {list(pipeline.classes_)}")
print(f"📊 Total Features : {pipeline.named_steps['tfidf'].max_features}")
print(f"🔧 Vectorizer     : TF-IDF")
print(f"🤖 Classifier     : {type(pipeline.named_steps['classifier']).__name__}")

print("\n" + "="*60)
print("✅ MODEL SIAP UNTUK DEPLOYMENT!")
print("="*60)

print("\n💡 File yang dibutuhkan untuk deployment:")
print("   1. sentiment_model.pkl (model yang sudah di-train)")
print("   2. app.py (FastAPI application)")
print("   3. requirements.txt (dependencies)")
print("   4. Procfile (untuk Railway deployment)")
print("   5. templates/index.html (frontend)")

print("\n🚀 Langkah selanjutnya:")
print("   → Buat aplikasi FastAPI untuk deployment")