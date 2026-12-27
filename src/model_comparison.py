import pandas as pd
import pickle
import os
import time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import LinearSVC

from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv(
    "data/raw/SMSSPAMCOLLECTION.csv",
    sep="\t",
    names=["label", "message"]
)
df = df.drop_duplicates()
X = df["message"]
y = df["label"]
#Convert labels into numbers
y = y.map({"ham": 0, "spam": 1})
# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

#TF-IDF
tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": LinearSVC(random_state=42),
    "XGBoost": XGBClassifier(
        eval_metric="logloss",
        random_state=42
    ),
    "Voting Ensemble": VotingClassifier(
    estimators=[
        ("lr", LogisticRegression()),
        ("nb", MultinomialNB()),
        ("svm", LinearSVC(random_state=42))
    ],
    voting="hard"
)
}

results = []

os.makedirs("models", exist_ok=True)

#Train and evaluate models
for name, model in models.items():

    start_time = time.time()

    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    end_time = time.time()

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "Training Time": end_time - start_time
    })

    # Save model
    with open(f"models/{name.replace(' ', '_').lower()}.pkl", "wb") as file:
        pickle.dump(model, file)

    print(f"{name} completed!")

# Compare results
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))


# Select best model using F1-score
best_model_name = results_df.loc[
    results_df["F1 Score"].idxmax(), "Algorithm"
]

print("\nBest Model:", best_model_name)
# Save best model and TF-IDF vectorizer

best_model = models[best_model_name]

with open("models/best_model.pkl", "wb") as file:
    pickle.dump(best_model, file)

with open("models/tfidf_vectorizer.pkl", "wb") as file:
    pickle.dump(tfidf, file)

print("\nBest model saved successfully!")
print("TF-IDF vectorizer saved successfully!")

