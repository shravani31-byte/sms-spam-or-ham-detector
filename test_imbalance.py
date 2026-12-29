import pandas as pd

from config import INTERIM_DATA_PATH
from src.train_split import TrainTestSplit
from src.feature_extraction import FeatureExtractor
from src.imbalance_handling import ImbalanceHandler

# Load cleaned data
data = pd.read_csv(
    INTERIM_DATA_PATH / "cleaned_data.csv"
)

# Train-test split
splitter = TrainTestSplit(data)
X_train, X_test, y_train, y_test = splitter.split_data()

# TF-IDF feature extraction
extractor = FeatureExtractor()

X_train_tfidf = extractor.fit_transform(X_train)
X_test_tfidf = extractor.transform(X_test)

# Random oversampling
handler = ImbalanceHandler(X_train_tfidf, y_train)

X_resampled, y_resampled = handler.random_oversampling()

print("\nFinal Training Shape:", X_resampled.shape)
print("Final Testing Shape:", X_test_tfidf.shape)