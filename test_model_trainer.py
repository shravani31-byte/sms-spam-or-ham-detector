import pandas as pd

from config import INTERIM_DATA_PATH
from src.train_split import TrainTestSplit
from src.feature_extraction import FeatureExtractor
from src.model_trainer import ModelTrainer

# Load dataset
data = pd.read_csv(INTERIM_DATA_PATH / "cleaned_data.csv")

# Train-test split
splitter = TrainTestSplit(data)
X_train, X_test, y_train, y_test = splitter.split_data()

# TF-IDF
extractor = FeatureExtractor()
X_train_tfidf = extractor.fit_transform(X_train)
X_test_tfidf = extractor.transform(X_test)

# Model training
trainer = ModelTrainer()

trainer.train_logistic_regression(X_train_tfidf, y_train)
trainer.train_knn(X_train_tfidf, y_train)
trainer.train_naive_bayes(X_train_tfidf, y_train)
trainer.train_decision_tree(X_train_tfidf, y_train)
trainer.train_random_forest(X_train_tfidf, y_train)
trainer.train_svm(X_train_tfidf, y_train)
trainer.train_xgboost(X_train_tfidf, y_train)
trainer.train_voting_classifier(X_train_tfidf, y_train)

print("\nTotal Models Trained:", len(trainer.models))
print("\nTrained Models:")
for name in trainer.models:
    print(name)