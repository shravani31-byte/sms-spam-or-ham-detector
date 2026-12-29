import joblib
from config import MODEL_PATH
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from sklearn.ensemble import VotingClassifier
from sklearn.preprocessing import LabelEncoder
class ModelTrainer:

    def __init__(self):
        self.models = {}
        self.label_encoder = LabelEncoder()


    def train_logistic_regression(self, X_train, y_train):
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        self.models["Logistic Regression"] = model
        print("Logistic Regression trained successfully!")
        return model

    def train_knn(self, X_train, y_train):
        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_train, y_train)
        self.models["KNN"] = model
        print("KNN trained successfully!")
        return model

    def train_naive_bayes(self, X_train, y_train):
        model = MultinomialNB()
        model.fit(X_train, y_train)
        self.models["Naive Bayes"] = model
        print("Naive Bayes trained successfully!")
        return model

    def train_decision_tree(self, X_train, y_train):
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X_train, y_train)
        self.models["Decision Tree"] = model
        print("Decision Tree trained successfully!")
        return model

    def train_random_forest(self, X_train, y_train):
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
        model.fit(X_train, y_train)
        self.models["Random Forest"] = model
        print("Random Forest trained successfully!")
        return model

    def train_svm(self, X_train, y_train):
        model = LinearSVC(random_state=42, max_iter=2000)
        model.fit(X_train, y_train)
        self.models["SVM"] = model
        print("SVM trained successfully!")
        return model

    def train_xgboost(self, X_train, y_train):
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            eval_metric="logloss"
        )

        model.fit(X_train, y_train_encoded)
        self.models["XGBoost"] = model
        print("XGBoost trained successfully!")

        return model

    def train_voting_classifier(self, X_train, y_train):

        estimators = [
            ("lr", LogisticRegression(max_iter=1000)),
            ("nb", MultinomialNB()),
            ("rf", RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )),
            ("svm", LinearSVC(random_state=42, max_iter=2000))
        ]
        model = VotingClassifier(
            estimators=estimators,
            voting="hard"
        )
        model.fit(X_train, y_train)
        self.models["Voting Classifier"] = model
        print("Voting Classifier trained successfully!")
        return model

    def save_best_model(self, model_name):

        MODEL_PATH.mkdir(parents=True, exist_ok=True)

        model = self.models[model_name]

        model_file = MODEL_PATH / "best_model.pkl"

        joblib.dump(model, model_file)

        print(f"{model_name} saved successfully!")
        print("Model Location:", model_file)