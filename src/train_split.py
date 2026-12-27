import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv(
    "data/raw/SMSSPAMCOLLECTION.csv",
    sep="\t",
    names=["label", "message"]
)
df = df.drop_duplicates()
X = df["message"]
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)