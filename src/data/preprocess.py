import pandas as pd
import string
import os
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

# Download nltk data (only first run)
nltk.download("stopwords")
nltk.download("wordnet")

# Paths
RAW_DATA_PATH = r"C:/Users/Hp/OneDrive/Desktop/railmadad/data/raw/complaints.csv"
PROCESSED_DATA_PATH = r"C:/Users/Hp/OneDrive/Desktop/railmadad/data/processed/complaints_clean.csv"

# Ensure output directory exists
os.makedirs("data/processed", exist_ok=True)

# Initialize NLP tools
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    # lowercase
    text = text.lower()

    # remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # remove stopwords
    words = [word for word in text.split() if word not in stop_words]

    # lemmatization
    words = [lemmatizer.lemmatize(word) for word in words]

    return " ".join(words)

def clean_category(cat):
    cat = cat.lower()
    cat = cat.replace(" ", "_").replace("/", "_").replace("&", "and")
    return cat

def preprocess():
    print("Loading dataset...")
    df = pd.read_csv(RAW_DATA_PATH)

    print("Cleaning text...")
    df["text"] = df["text"].astype(str).apply(clean_text)

    print("Normalizing categories...")
    df["category"] = df["category"].astype(str).apply(clean_category)

    print("Shuffling data...")
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print("Saving processed dataset...")
    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print(f"Done! Clean file saved to: {PROCESSED_DATA_PATH}")

if __name__ == "__main__":
    preprocess()
