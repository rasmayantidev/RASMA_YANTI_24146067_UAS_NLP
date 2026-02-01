import pandas as pd
import nltk
import re

from nltk.tokenize import wordpunct_tokenize
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

nltk.download('stopwords')

# BACA CSV
data = pd.read_csv("dataset/data.csv", sep=';')

# RENAME KOLOM
data.columns = ['text', 'label']

# BERSIHKAN KUTIP
data['text'] = data['text'].astype(str).str.replace('"', '', regex=False)
data['label'] = data['label'].astype(str).str.replace('"', '', regex=False)

# HAPUS DATA KOSONG
data = data.dropna().reset_index(drop=True)

print("Jumlah Data:", data.shape)
print(data.head())

stop_words = set(stopwords.words('indonesian'))

factory = StemmerFactory()
stemmer = factory.create_stemmer()

def preprocessing(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = wordpunct_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [stemmer.stem(w) for w in tokens]
    return ' '.join(tokens)

data['clean_text'] = data['text'].apply(preprocessing)

print(data[['text', 'clean_text']].head())
