import pandas as pd

from config import INTERIM_DATA_PATH
from src.train_split import TrainTestSplit
from src.feature_extraction import FeatureExtractor

# Load cleaned data
data = pd.read_csv(
    INTERIM_DATA_PATH / "cleaned_data.csv"
)

# Train-test split
splitter = TrainTestSplit(data)

X_train, X_test, y_train, y_test = splitter.split_data()

# Feature extraction
extractor = FeatureExtractor()

X_train_tfidf = extractor.fit_transform(X_train)

X_test_tfidf = extractor.transform(X_test)

print("\nFinal Shapes:")
print("X_train:", X_train_tfidf.shape)
print("X_test:", X_test_tfidf.shape)