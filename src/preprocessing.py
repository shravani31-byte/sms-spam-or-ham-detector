import pandas as pd
import string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
# from nltk.stem import WordNetLemmatizer
df = pd.read_csv(
    "data/raw/SMSSPAMCOLLECTION.csv",
    sep="\t",
    names=["label", "message"]
)

df = df.drop_duplicates()

df["clean_message"] = df["message"].str.lower()
# print(df[["message", "clean_message"]].head(10))

# Remove punctuation
table = str.maketrans("", "", string.punctuation)

df["clean_message"] = df["clean_message"].apply(
    lambda text: text.translate(table)
)
# print(df[["message", "clean_message"]].head(10))
# Tokenization
df["tokens"] = df["clean_message"].apply(lambda text: text.split())
print(df[["clean_message", "tokens"]].head(10))
stop_words = set(stopwords.words('english'))

# Preserve important negation words
stop_words = stop_words - {'not', 'no', 'nor'} #stopwords are commonly used words

# Remove stopwords
df["tokens_without_stopwords"] = df["tokens"].apply(
    lambda words: [word for word in words if word not in stop_words]
)

# 
stemmer = PorterStemmer()

df["stemmed_tokens"] = df["tokens_without_stopwords"].apply(
    lambda words: [stemmer.stem(word) for word in words]
)

print(df[["tokens_without_stopwords", "stemmed_tokens"]].head(10))