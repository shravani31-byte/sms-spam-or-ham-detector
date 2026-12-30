import joblib
import pandas as pd

from config import MODEL_PATH
from src.preprocessing import TextPreprocessor


class SpamPredictor:

    def __init__(self):

        self.model = joblib.load(
            MODEL_PATH / "best_model.pkl"
        )

        self.vectorizer = joblib.load(
            MODEL_PATH / "tfidf_vectorizer.pkl"
        )

        self.preprocessor = TextPreprocessor(
            pd.DataFrame({"label": [], "message": []})
        )

    def predict(self, message):

        # Preprocess message
        cleaned_message = self.preprocessor.preprocess_text(message)

        # Convert text into TF-IDF features
        message_tfidf = self.vectorizer.transform([cleaned_message])

        # Make prediction
        prediction = self.model.predict(message_tfidf)

        return prediction[0]
