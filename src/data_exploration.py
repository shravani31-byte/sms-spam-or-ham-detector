import pandas as pd
df=pd.read_csv(
    "data/raw/SMSSPAMCOLLECTION.csv",
    sep="\t",
    names=["label", "message"])
print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df["label"].value_counts())
print(df.duplicated().sum())

df = df.drop_duplicates()

print(df.shape)
print(df.duplicated().sum())