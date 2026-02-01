📌 PROJECT UAS
Analisis Sentimen Komentar Menggunakan Naive Bayes (Python)
1️⃣ Persiapan Lingkungan (INSTALL)
🔹 1. Install Python

Gunakan Python 3.9+

Cek:

python --version

🔹 2. Buat Folder Project
sentiment-analysis-uas/
│
├── dataset/
│   └── data.csv
│
├── main.py
├── requirements.txt
└── README.md

🔹 3. Buat Virtual Environment (Opsional tapi disarankan)
python -m venv venv


Aktifkan:

Windows

venv\Scripts\activate


Linux / Mac

source venv/bin/activate

🔹 4. Install Library

Buat file requirements.txt

pandas
numpy
scikit-learn
nltk
Sastrawi


Install:

pip install -r requirements.txt

🔹 5. Download Resource NLTK

Masuk Python:

python


Lalu:

import nltk
nltk.download('punkt')
nltk.download('stopwords')
exit()

2️⃣ Struktur Dataset CSV

Dataset kamu WAJIB memiliki format seperti ini:

text,label
"Pelayanannya sangat baik",positif
"Aplikasi sering error",negatif
"Biasa saja",netral


📌 Keterangan

text → komentar

label → positif / negatif / netral

👉 Nama file bebas, asal disesuaikan di kode.

3️⃣ Source Code UTAMA (main.py)
# ================================
# IMPORT LIBRARY
# ================================
import pandas as pd
import re
import nltk

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ================================
# LOAD DATASET
# ================================
# GANTI nama file CSV sesuai data kamu
data = pd.read_csv("dataset/data.csv")

print("Jumlah Data:", data.shape)
print(data.head())

# ================================
# PREPROCESSING TEXT
# ================================
stop_words = set(stopwords.words('indonesian'))

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def preprocessing(text):
    # Case Folding
    text = text.lower()
    
    # Hapus angka dan simbol
    text = re.sub(r'[^a-z\s]', '', text)
    
    # Tokenizing
    tokens = word_tokenize(text)
    
    # Stopword Removal + Stemming
    tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    
    return " ".join(tokens)

data['clean_text'] = data['text'].apply(preprocessing)

print("\nContoh Hasil Preprocessing:")
print(data[['text', 'clean_text']].head())

# ================================
# PEMBAGIAN DATASET
# ================================
X = data['clean_text']
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
)

print("\nJumlah Data Training:", X_train.shape[0])
print("Jumlah Data Testing:", X_test.shape[0])

# ================================
# TF-IDF VECTORIZATION
# ================================
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ================================
# TRAINING MODEL NAIVE BAYES
# ================================
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

print("\nModel Naive Bayes berhasil dilatih")

# ================================
# PREDIKSI & EVALUASI
# ================================
y_pred = model.predict(X_test_tfidf)

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\n=== CONFUSION MATRIX ===")
print(confusion_matrix(y_test, y_pred))

4️⃣ Penjelasan Sesuai Soal UAS
🔹 A. Sumber Dataset

Dataset berupa file CSV komentar yang telah diberi label sentimen:

Positif

Negatif

Netral

🔹 B. Preprocessing Teks

Tahapan yang dilakukan:

Case Folding → mengubah teks ke huruf kecil

Tokenizing → memecah kalimat menjadi kata

Stopword Removal → menghapus kata tidak penting

Stemming → mengubah kata ke bentuk dasar (Sastrawi)

🔹 C. Pembagian Dataset

80% Training

20% Testing

Menggunakan:

train_test_split()

🔹 D. Algoritma Naive Bayes

Digunakan:

MultinomialNB()


📌 Konsep Singkat Naive Bayes

Berdasarkan Teorema Bayes

Mengasumsikan setiap kata saling independen

Cocok untuk teks dan TF-IDF

🔹 E. Evaluasi Model

Menggunakan:

Accuracy

Precision

Recall

F1-Score

Confusion Matrix

classification_report()
confusion_matrix()

5️⃣ Cara Menjalankan Project
python main.py


Output akan menampilkan:

Jumlah data

Hasil preprocessing

Proses training

Classification report

Confusion matrix

6️⃣ Cara Upload & Ganti Dataset CSV

Masukkan file CSV ke folder:

dataset/


Sesuaikan nama file:

pd.read_csv("dataset/data.csv")


Pastikan kolom:

text,label