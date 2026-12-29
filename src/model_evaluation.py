import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


class ModelEvaluation:

    def __init__(self):
        self.results = []

    def evaluate_model(self, model, X_test, y_test, model_name, label_encoder=None):

        y_pred = model.predict(X_test)

    # Convert XGBoost predictions back to original labels
        if model_name == "XGBoost":
            y_pred = label_encoder.inverse_transform(y_pred.astype(int))

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, pos_label="spam", zero_division=0
        )

        cm = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

        print(f"\n{model_name} Evaluation")
        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)
        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, zero_division=0))

        result = {
            "Algorithm": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        }

        self.results.append(result)

        return result
    def evaluate_all_models(self, models, X_test, y_test, label_encoder=None):

        for model_name, model in models.items():

            self.evaluate_model(
                model=model,
                X_test=X_test,
                y_test=y_test,
                model_name=model_name,
                label_encoder=label_encoder
            )

    def compare_models(self):

        results_df = pd.DataFrame(self.results)

        results_df = results_df.sort_values(
            by="F1 Score",
            ascending=False
        )

        print("\nMODEL COMPARISON")
        print(results_df.to_string(index=False))

        return results_df
