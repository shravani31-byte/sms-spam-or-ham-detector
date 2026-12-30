import pandas as pd

from config import INTERIM_DATA_PATH
from src.train_split import TrainTestSplit
from src.feature_extraction import FeatureExtractor
from src.model_trainer import ModelTrainer
from src.model_evaluation import ModelEvaluation


def main():

    # 1. Load cleaned dataset
    print("\nLoading Dataset...")

    data = pd.read_csv(INTERIM_DATA_PATH / "cleaned_data.csv")

    # 2. Split dataset
    print("\nSplitting Dataset...")

    splitter = TrainTestSplit(data)

    X_train, X_test, y_train, y_test = splitter.split_data()

    # 3. Feature extraction
    print("\nApplying TF-IDF...")

    extractor = FeatureExtractor()

    X_train_tfidf = extractor.fit_transform(X_train)
    X_test_tfidf = extractor.transform(X_test)

    # 4. Train models
    print("\nTraining Models...")

    trainer = ModelTrainer()

    trainer.train_logistic_regression(X_train_tfidf, y_train)
    trainer.train_knn(X_train_tfidf, y_train)
    trainer.train_naive_bayes(X_train_tfidf, y_train)
    trainer.train_decision_tree(X_train_tfidf, y_train)
    trainer.train_random_forest(X_train_tfidf, y_train)
    trainer.train_svm(X_train_tfidf, y_train)
    trainer.train_xgboost(X_train_tfidf, y_train)
    trainer.train_voting_classifier(X_train_tfidf, y_train)

    # 5. Evaluate models
    print("\nEvaluating Models...")

    evaluator = ModelEvaluation()

    evaluator.evaluate_all_models(
        trainer.models,
        X_test_tfidf,
        y_test,
        trainer.label_encoder
    )

    # 6. Compare models
    results = evaluator.compare_models()

    # 7. Select best model
    best_model_name = results.iloc[0]["Algorithm"]

    print("\nBest Model:", best_model_name)

    # 8. Save best model
    trainer.save_best_model(best_model_name)

    # 9. Save TF-IDF vectorizer
    extractor.save_vectorizer()

    print("\nML Pipeline Completed Successfully!")


if __name__ == "__main__":
    main()