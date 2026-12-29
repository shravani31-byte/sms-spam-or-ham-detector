import pandas as pd

from config import INTERIM_DATA_PATH
from src.preprocessing import TextPreprocessor

# Load existing cleaned dataset
file_path = INTERIM_DATA_PATH / "cleaned_data.csv"
data = pd.read_csv(file_path)

# Create preprocessor object
preprocessor = TextPreprocessor(data)

# Apply preprocessing
processed_data = preprocessor.preprocess_dataset()

# Save back to the same CSV
processed_data.to_csv(file_path, index=False)

print("\nPreprocessed data saved successfully!")

# Display original and processed messages
print(processed_data[["message", "cleaned_message"]].head())