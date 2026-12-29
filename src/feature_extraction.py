from sklearn.feature_extraction.text import TfidfVectorizer


class FeatureExtractor:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000
        )

    def fit_transform(self, X_train):

        X_train_tfidf = self.vectorizer.fit_transform(X_train)

        print("TF-IDF Training Shape:", X_train_tfidf.shape)

        return X_train_tfidf

    def transform(self, X_test):

        X_test_tfidf = self.vectorizer.transform(X_test)

        print("TF-IDF Testing Shape:", X_test_tfidf.shape)

        return X_test_tfidf