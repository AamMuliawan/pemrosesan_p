import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# ========================================
# 1. LOAD DATASET
# ========================================
print("="*50)
print("LOADING DATASET...")
print("="*50)

df = pd.read_csv("tokopedia-product-reviews-2019.csv")
print(f"✅ Dataset dimuat: {df.shape[0]} baris")

# ========================================
# 2. IDENTIFIKASI KOLOM
# ========================================
print("\n" + "="*50)
print("IDENTIFIKASI KOLOM")
print("="*50)

# Sesuaikan nama kolom dengan dataset Anda
# Biasanya nama kolom: 'review', 'rating', 'text', 'content', dll
print("Kolom yang tersedia:")
for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

# GANTI NAMA KOLOM INI SESUAI DATASET ANDA!
# Contoh kemungkinan nama kolom:
review_col = 'text'  # atau 'review', 'text', 'review_text'
rating_col = 'rating'   # atau 'score', 'rate'

# Cek apakah kolom ada
try:
    print(f"\n✅ Kolom review: '{review_col}'")
    print(f"✅ Kolom rating: '{rating_col}'")
    print(f"Contoh data:")
    print(df[[review_col, rating_col]].head())
except KeyError:
    print("\n⚠️ PERINGATAN: Nama kolom tidak cocok!")
    print("Silakan sesuaikan nama kolom di baris 29-30")
    print(f"Kolom tersedia: {df.columns.tolist()}")

# ========================================
# 3. LABELING SENTIMENT BERDASARKAN RATING
# ========================================
print("\n" + "="*50)
print("LABELING SENTIMENT")
print("="*50)

def create_sentiment_label(rating):
    """
    Mengubah rating menjadi label sentiment
    Rating 4-5: Positif
    Rating 3: Netral
    Rating 1-2: Negatif
    """
    if rating >= 4:
        return 'Positif'
    elif rating == 3:
        return 'Netral'
    else:
        return 'Negatif'

# Buat kolom sentiment
df['sentiment'] = df[rating_col].apply(create_sentiment_label)

print("Distribusi Sentiment:")
print(df['sentiment'].value_counts())
print("\nPersentase:")
print(df['sentiment'].value_counts(normalize=True) * 100)

# Visualisasi distribusi sentiment
plt.figure(figsize=(10, 6))
sentiment_counts = df['sentiment'].value_counts()
colors = {'Positif': 'green', 'Netral': 'orange', 'Negatif': 'red'}
bars = plt.bar(sentiment_counts.index, sentiment_counts.values, 
               color=[colors[x] for x in sentiment_counts.index],
               edgecolor='black', alpha=0.7)

plt.title('Distribusi Sentiment Review', fontsize=16, fontweight='bold')
plt.xlabel('Sentiment', fontsize=12)
plt.ylabel('Jumlah Review', fontsize=12)
plt.grid(axis='y', alpha=0.3)

# Tambahkan label nilai di atas bar
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}',
             ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('distribusi_sentiment.png', dpi=300, bbox_inches='tight')
print("\n✅ Grafik disimpan: distribusi_sentiment.png")
plt.show()

# ========================================
# 4. HANDLING MISSING VALUES & DUPLICATES
# ========================================
print("\n" + "="*50)
print("DATA CLEANING")
print("="*50)

# Cek missing values
print(f"Missing values sebelum cleaning:")
print(df[[review_col, rating_col, 'sentiment']].isnull().sum())

# Hapus baris dengan review kosong
df = df.dropna(subset=[review_col])
df = df[df[review_col].str.strip() != '']

# Hapus duplikat
df_before = len(df)
df = df.drop_duplicates(subset=[review_col])
df_after = len(df)

print(f"\n✅ Data setelah cleaning:")
print(f"   - Data dihapus: {df_before - df_after}")
print(f"   - Total data: {df_after}")

# ========================================
# 5. TEXT PREPROCESSING
# ========================================
print("\n" + "="*50)
print("TEXT PREPROCESSING")
print("="*50)

def preprocess_text(text):
    """
    Preprocessing text:
    - Lowercase
    - Hapus angka
    - Hapus karakter khusus
    - Hapus extra whitespace
    """
    # Convert to lowercase
    text = text.lower()
    
    # Hapus URL
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Hapus email
    text = re.sub(r'\S+@\S+', '', text)
    
    # Hapus mention (@username)
    text = re.sub(r'@\w+', '', text)
    
    # Hapus hashtag (#)
    text = re.sub(r'#\w+', '', text)
    
    # Hapus angka
    text = re.sub(r'\d+', '', text)
    
    # Hapus karakter khusus, hanya simpan huruf dan spasi
    text = re.sub(r'[^a-z\s]', ' ', text)
    
    # Hapus extra whitespace
    text = ' '.join(text.split())
    
    return text

# Terapkan preprocessing
print("Memproses text...")
df['review_clean'] = df[review_col].astype(str).apply(preprocess_text)

# Hapus review yang jadi kosong setelah preprocessing
df = df[df['review_clean'].str.strip() != '']

print(f"✅ Preprocessing selesai!")
print(f"Total data final: {len(df)}")

# Contoh hasil preprocessing
print("\n" + "="*50)
print("CONTOH HASIL PREPROCESSING")
print("="*50)
for i in range(min(3, len(df))):
    print(f"\n[Contoh {i+1}]")
    print(f"Original : {df[review_col].iloc[i][:100]}...")
    print(f"Cleaned  : {df['review_clean'].iloc[i][:100]}...")
    print(f"Sentiment: {df['sentiment'].iloc[i]}")

# ========================================
# 6. ANALISIS KATA TERATAS PER SENTIMENT
# ========================================
print("\n" + "="*50)
print("ANALISIS KATA TERATAS PER SENTIMENT")
print("="*50)

def get_top_words(texts, n=10):
    """Mendapatkan top N kata terbanyak"""
    words = ' '.join(texts).split()
    # Filter stopwords sederhana
    common_words = ['yang', 'dan', 'di', 'dengan', 'untuk', 'ini', 'itu', 
                   'tidak', 'ke', 'dari', 'ya', 'sudah', 'saya', 'juga']
    words = [w for w in words if w not in common_words and len(w) > 2]
    return Counter(words).most_common(n)

for sentiment in ['Positif', 'Netral', 'Negatif']:
    texts = df[df['sentiment'] == sentiment]['review_clean']
    top_words = get_top_words(texts, 10)
    print(f"\n{sentiment}:")
    for word, count in top_words:
        print(f"   {word}: {count}")

# ========================================
# 7. SIMPAN DATA BERSIH
# ========================================
print("\n" + "="*50)
print("MENYIMPAN DATA")
print("="*50)

# Pilih kolom yang diperlukan
df_final = df[[review_col, rating_col, 'sentiment', 'review_clean']].copy()

# Simpan ke CSV
df_final.to_csv('tokopedia_cleaned.csv', index=False)
print("✅ Data bersih disimpan: tokopedia_cleaned.csv")

print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print(f"Total data final: {len(df_final)}")
print(f"\nDistribusi sentiment:")
print(df_final['sentiment'].value_counts())

print("\n✅ PREPROCESSING SELESAI!")
print("\n💡 File yang dihasilkan:")
print("   1. tokopedia_cleaned.csv (data bersih untuk modeling)")
print("   2. distribusi_sentiment.png (visualisasi)")
print("\n🚀 Langkah selanjutnya: Perbandingan Algoritma + Heatmap")