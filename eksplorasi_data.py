import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ========================================
# 1. LOAD DATASET
# ========================================
print("="*50)
print("LOADING DATASET...")
print("="*50)

# Ganti path sesuai lokasi file Anda
df = pd.read_csv("tokopedia-product-reviews-2019.csv")

print(f"✅ Dataset berhasil dimuat!")
print(f"Jumlah baris: {df.shape[0]}")
print(f"Jumlah kolom: {df.shape[1]}")

# ========================================
# 2. MELIHAT STRUKTUR DATA
# ========================================
print("\n" + "="*50)
print("STRUKTUR DATA")
print("="*50)
print(df.head(10))

print("\n" + "="*50)
print("INFO DATASET")
print("="*50)
print(df.info())

print("\n" + "="*50)
print("DESKRIPSI STATISTIK")
print("="*50)
print(df.describe())

# ========================================
# 3. CEK MISSING VALUES
# ========================================
print("\n" + "="*50)
print("CEK MISSING VALUES")
print("="*50)
missing = df.isnull().sum()
print(missing[missing > 0])

if missing.sum() == 0:
    print("✅ Tidak ada missing values!")
else:
    print(f"⚠️ Total missing values: {missing.sum()}")

# ========================================
# 4. CEK NAMA KOLOM
# ========================================
print("\n" + "="*50)
print("NAMA KOLOM DATASET")
print("="*50)
print(df.columns.tolist())

# ========================================
# 5. LIHAT CONTOH REVIEW
# ========================================
print("\n" + "="*50)
print("CONTOH REVIEW")
print("="*50)

# Cari kolom yang berisi review text
review_columns = [col for col in df.columns if 'review' in col.lower() or 'text' in col.lower() or 'content' in col.lower()]
rating_columns = [col for col in df.columns if 'rating' in col.lower() or 'score' in col.lower()]

print(f"Kolom Review: {review_columns}")
print(f"Kolom Rating: {rating_columns}")

# Tampilkan 5 contoh review
if review_columns:
    print(f"\nContoh dari kolom '{review_columns[0]}':")
    for i in range(min(5, len(df))):
        print(f"\n[{i+1}] {df[review_columns[0]].iloc[i]}")

# ========================================
# 6. DISTRIBUSI RATING
# ========================================
if rating_columns:
    print("\n" + "="*50)
    print("DISTRIBUSI RATING")
    print("="*50)
    
    rating_col = rating_columns[0]
    print(df[rating_col].value_counts().sort_index())
    
    # Visualisasi
    plt.figure(figsize=(10, 6))
    df[rating_col].value_counts().sort_index().plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title('Distribusi Rating Produk', fontsize=16, fontweight='bold')
    plt.xlabel('Rating', fontsize=12)
    plt.ylabel('Jumlah Review', fontsize=12)
    plt.xticks(rotation=0)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('distribusi_rating.png', dpi=300, bbox_inches='tight')
    print("✅ Grafik disimpan: distribusi_rating.png")
    plt.show()

# ========================================
# 7. ANALISIS PANJANG REVIEW
# ========================================
if review_columns:
    print("\n" + "="*50)
    print("ANALISIS PANJANG REVIEW")
    print("="*50)
    
    review_col = review_columns[0]
    
    # Hitung panjang review
    df['review_length'] = df[review_col].astype(str).apply(len)
    df['review_words'] = df[review_col].astype(str).apply(lambda x: len(x.split()))
    
    print(f"Rata-rata panjang karakter: {df['review_length'].mean():.2f}")
    print(f"Rata-rata jumlah kata: {df['review_words'].mean():.2f}")
    print(f"Review terpendek: {df['review_length'].min()} karakter")
    print(f"Review terpanjang: {df['review_length'].max()} karakter")
    
    # Visualisasi
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Histogram panjang karakter
    axes[0].hist(df['review_length'], bins=50, color='coral', edgecolor='black', alpha=0.7)
    axes[0].set_title('Distribusi Panjang Review (Karakter)', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Jumlah Karakter', fontsize=12)
    axes[0].set_ylabel('Frekuensi', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Histogram jumlah kata
    axes[1].hist(df['review_words'], bins=50, color='lightgreen', edgecolor='black', alpha=0.7)
    axes[1].set_title('Distribusi Jumlah Kata dalam Review', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Jumlah Kata', fontsize=12)
    axes[1].set_ylabel('Frekuensi', fontsize=12)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('analisis_panjang_review.png', dpi=300, bbox_inches='tight')
    print("✅ Grafik disimpan: analisis_panjang_review.png")
    plt.show()

print("\n" + "="*50)
print("EKSPLORASI DATA SELESAI!")
print("="*50)
print("\n💡 Langkah selanjutnya:")
print("1. Labeling data berdasarkan rating")
print("2. Preprocessing text")
print("3. Perbandingan algoritma")