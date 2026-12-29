import pandas as pd

from config import INTERIM_DATA_PATH
from src.train_split import TrainTestSplit

# Load cleaned dataset
data = pd.read_csv(
    INTERIM_DATA_PATH / "cleaned_data.csv"
)

# Create object
splitter = TrainTestSplit(data)

# Perform train-test split
X_train, X_test, y_train, y_test = splitter.split_data()