import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv(
    "data/raw/SMSSPAMCOLLECTION.csv",
    sep="\t",
    names=["label", "message"])
# print(df.info())
# print(df.isnull().sum())
# print(df["label"].value_counts())

df["message_length"] = df["message"].apply(len)
print(df[["label","message_length"]].head())
sns.countplot(data=df, x="label")

print(df.groupby("label")["message_length"].mean())
print(df["message"].sample(10))

df["clean_message"] = df["message"].str.lower()

print(df[["message", "clean_message"]].head())

plt.figure(figsize=(8,5))

sns.boxplot(
    data=df,
    x="label",
    y="message_length"
)

plt.title("Message Length: Spam vs Ham")
plt.xlabel("Message Type")
plt.ylabel("Message Length")

plt.show()
plt.figure(figsize=(8,5))

sns.histplot(
    data=df,
    x="message_length",
    hue="label",
    bins=40,
    kde=True

)
plt.title("Message Length Distribution: Spam vs Ham")
plt.xlabel("Message Length (Characters)")
plt.ylabel("Number of Messages")

plt.show()

# plt.title("Spam vs Ham Distribution")
# plt.xlabel("Message Type")
# plt.ylabel("Count")

# plt.show()