import pandas as pd

from config import INTERIM_DATA_PATH
from src.train_split import TrainTestSplit
from src.feature_extraction import FeatureExtractor
from src.model_trainer import ModelTrainer
from src.model_evaluation import ModelEvaluation


# 1. Load cleaned dataset
data = pd.read_csv(INTERIM_DATA_PATH / "cleaned_data.csv")


# 2. Split dataset
splitter = TrainTestSplit(data)

X_train, X_test, y_train, y_test = splitter.split_data()


# 3. Apply TF-IDF
extractor = FeatureExtractor()

X_train_tfidf = extractor.fit_transform(X_train)
X_test_tfidf = extractor.transform(X_test)


# 4. Train all models
trainer = ModelTrainer()

trainer.train_logistic_regression(X_train_tfidf, y_train)
trainer.train_knn(X_train_tfidf, y_train)
trainer.train_naive_bayes(X_train_tfidf, y_train)
trainer.train_decision_tree(X_train_tfidf, y_train)
trainer.train_random_forest(X_train_tfidf, y_train)
trainer.train_svm(X_train_tfidf, y_train)
trainer.train_xgboost(X_train_tfidf, y_train)
trainer.train_voting_classifier(X_train_tfidf, y_train)


# 5. Evaluate all models
evaluator = ModelEvaluation()

evaluator.evaluate_all_models(
    models=trainer.models,
    X_test=X_test_tfidf,
    y_test=y_test,
    label_encoder=trainer.label_encoder
)


# 6. Compare models
results = evaluator.compare_models()

# Save best model
trainer.save_best_model("SVM")

# Save TF-IDF vectorizer
extractor.save_vectorizer()