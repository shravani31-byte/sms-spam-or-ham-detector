import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer #TfidfVectorizer is used convert text into numeric

df = pd.read_csv(
    "data/raw/SMSSPAMCOLLECTION.csv",
    sep="\t",
    names=["label", "message"]
)
df = df.drop_duplicates()
# Convert text into lowercase
df["message"] = df["message"].str.lower()

# Separate input and output
X = df["message"]
y = df["label"]

# Convert text into numerical features
tfidf = TfidfVectorizer()

X_tfidf = tfidf.fit_transform(X)

print("Original messages:", X.shape)
print("TF-IDF matrix:", X_tfidf.shape)