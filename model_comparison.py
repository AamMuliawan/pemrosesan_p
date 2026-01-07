import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, classification_report, confusion_matrix)
import time
import warnings
warnings.filterwarnings('ignore')

# Algoritma yang akan dibandingkan
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

# ========================================
# 1. LOAD DATA
# ========================================
print("="*60)
print("MEMUAT DATA BERSIH")
print("="*60)

df = pd.read_csv('tokopedia_cleaned.csv')
print(f"✅ Data dimuat: {len(df)} baris")
print(f"\nDistribusi sentiment:")
print(df['sentiment'].value_counts())

# ========================================
# 2. SPLIT DATA
# ========================================
print("\n" + "="*60)
print("SPLIT DATA: TRAINING & TESTING")
print("="*60)

X = df['review_clean']
y = df['sentiment']

# Split 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42, 
    stratify=y  # Pastikan distribusi sentiment seimbang
)

print(f"✅ Data Training: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
print(f"✅ Data Testing : {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)")

print("\nDistribusi Training:")
print(y_train.value_counts())
print("\nDistribusi Testing:")
print(y_test.value_counts())

# ========================================
# 3. DEFINISI MODEL
# ========================================
print("\n" + "="*60)
print("DEFINISI MODEL YANG AKAN DIBANDINGKAN")
print("="*60)

models = {
    'Naive Bayes': MultinomialNB(),
    
    'Logistic Regression': LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    
    'SVM (Linear)': SVC(
        kernel='linear',
        C=1.0,
        probability=True,
        random_state=42
    ),
    
    'Random Forest': RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
    
    'Decision Tree': DecisionTreeClassifier(
        random_state=42,
        max_depth=20
    )
}

print("Model yang akan dibandingkan:")
for i, name in enumerate(models.keys(), 1):
    print(f"  {i}. {name}")

# ========================================
# 4. TRAINING & EVALUASI SEMUA MODEL
# ========================================
print("\n" + "="*60)
print("TRAINING & EVALUASI MODEL")
print("="*60)

results = []

for name, model in models.items():
    print(f"\n{'='*60}")
    print(f"🔄 Training: {name}")
    print(f"{'='*60}")
    
    # Start timer
    start_time = time.time()
    
    # Create pipeline: TF-IDF + Model
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            stop_words=None  # Untuk bahasa Indonesia, bisa custom stopwords
        )),
        ('classifier', model)
    ])
    
    # Training
    pipeline.fit(X_train, y_train)
    
    # Prediction
    y_pred = pipeline.predict(X_test)
    
    # Calculate time
    elapsed_time = time.time() - start_time
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Store results
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'Training Time (s)': elapsed_time
    })
    
    print(f"✅ {name} selesai!")
    print(f"   Accuracy : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall   : {recall:.4f}")
    print(f"   F1-Score : {f1:.4f}")
    print(f"   Time     : {elapsed_time:.2f}s")

# ========================================
# 5. HASIL PERBANDINGAN
# ========================================
print("\n" + "="*60)
print("HASIL PERBANDINGAN SEMUA MODEL")
print("="*60)

df_results = pd.DataFrame(results)
df_results = df_results.sort_values('Accuracy', ascending=False)

print("\n" + df_results.to_string(index=False))

# Simpan ke CSV
df_results.to_csv('model_comparison_results.csv', index=False)
print("\n✅ Hasil disimpan: model_comparison_results.csv")

# ========================================
# 6. VISUALISASI: HEATMAP PERBANDINGAN
# ========================================
print("\n" + "="*60)
print("MEMBUAT HEATMAP PERBANDINGAN")
print("="*60)

# Prepare data untuk heatmap (tanpa kolom Time)
df_heatmap = df_results[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']].copy()
df_heatmap.set_index('Model', inplace=True)

# Create heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    df_heatmap, 
    annot=True, 
    fmt='.4f',
    cmap='RdYlGn',  # Red-Yellow-Green colormap
    cbar_kws={'label': 'Score'},
    linewidths=0.5,
    linecolor='gray',
    vmin=0.5,  # Minimum value untuk color scale
    vmax=1.0   # Maximum value
)

plt.title('Perbandingan Performa Model Sentiment Analysis\nTokopedia Product Reviews', 
          fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Metrik Evaluasi', fontsize=12, fontweight='bold')
plt.ylabel('Model Machine Learning', fontsize=12, fontweight='bold')
plt.xticks(rotation=0, fontsize=11)
plt.yticks(rotation=0, fontsize=11)
plt.tight_layout()

# Simpan heatmap
plt.savefig('heatmap_perbandingan_model.png', dpi=300, bbox_inches='tight')
print("✅ Heatmap disimpan: heatmap_perbandingan_model.png")
plt.show()

# ========================================
# 7. VISUALISASI: BAR CHART ACCURACY
# ========================================
print("\n" + "="*60)
print("MEMBUAT BAR CHART ACCURACY")
print("="*60)

plt.figure(figsize=(12, 6))
colors = ['#2ecc71' if acc == df_results['Accuracy'].max() 
          else '#3498db' for acc in df_results['Accuracy']]

bars = plt.bar(df_results['Model'], df_results['Accuracy'] * 100, 
               color=colors, edgecolor='black', linewidth=1.5, alpha=0.8)

plt.title('Perbandingan Accuracy Model', fontsize=16, fontweight='bold', pad=20)
plt.xlabel('Model', fontsize=12, fontweight='bold')
plt.ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
plt.ylim(80, 100)
plt.grid(axis='y', alpha=0.3, linestyle='--')
plt.xticks(rotation=15, ha='right')

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.2f}%',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Bar chart disimpan: accuracy_comparison.png")
plt.show()

# ========================================
# 8. VISUALISASI: RADAR CHART
# ========================================
print("\n" + "="*60)
print("MEMBUAT RADAR CHART")
print("="*60)

# Ambil top 3 model berdasarkan accuracy
top_models = df_results.head(3)

# Setup radar chart
categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
N = len(categories)

# Compute angle for each axis
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

# Initialize plot
fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

# Plot data for each model
colors_radar = ['#e74c3c', '#3498db', '#2ecc71']
for idx, (_, row) in enumerate(top_models.iterrows()):
    values = [row['Accuracy'], row['Precision'], row['Recall'], row['F1-Score']]
    values += values[:1]
    
    ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'], 
            color=colors_radar[idx])
    ax.fill(angles, values, alpha=0.15, color=colors_radar[idx])

# Fix axis
ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, size=12, fontweight='bold')
ax.set_ylim(0.8, 1.0)
ax.set_yticks([0.8, 0.85, 0.9, 0.95, 1.0])
ax.set_yticklabels(['80%', '85%', '90%', '95%', '100%'], size=10)
ax.grid(True, linestyle='--', alpha=0.3)

plt.title('Radar Chart: Top 3 Models Comparison', 
          size=16, fontweight='bold', pad=30)
plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)

plt.tight_layout()
plt.savefig('radar_chart_comparison.png', dpi=300, bbox_inches='tight')
print("✅ Radar chart disimpan: radar_chart_comparison.png")
plt.show()

# ========================================
# 9. KESIMPULAN
# ========================================
print("\n" + "="*60)
print("KESIMPULAN PERBANDINGAN MODEL")
print("="*60)

best_model = df_results.iloc[0]
print(f"\n🏆 MODEL TERBAIK: {best_model['Model']}")
print(f"   • Accuracy : {best_model['Accuracy']*100:.2f}%")
print(f"   • Precision: {best_model['Precision']*100:.2f}%")
print(f"   • Recall   : {best_model['Recall']*100:.2f}%")
print(f"   • F1-Score : {best_model['F1-Score']*100:.2f}%")
print(f"   • Time     : {best_model['Training Time (s)']:.2f}s")

print("\n💡 ALASAN MEMILIH MODEL INI:")
print(f"   1. Memiliki accuracy tertinggi ({best_model['Accuracy']*100:.2f}%)")
print(f"   2. Performa seimbang di semua metrik")
print(f"   3. Cocok untuk klasifikasi text sentiment analysis")

print("\n" + "="*60)
print("✅ PERBANDINGAN MODEL SELESAI!")
print("="*60)
print("\n📁 File yang dihasilkan:")
print("   1. model_comparison_results.csv")
print("   2. heatmap_perbandingan_model.png")
print("   3. accuracy_comparison.png")
print("   4. radar_chart_comparison.png")
print("\n🚀 Langkah selanjutnya: Training model terbaik & simpan untuk deployment")