from src.data_loader import DataLoader
from src.data_cleaner import DataCleaner
from src.outlier_Analysis import OutlierAnalyzer

# Load dataset
import pandas as pd
from config import INTERIM_DATA_PATH

cleaned_data = pd.read_csv(
    INTERIM_DATA_PATH / "cleaned_data.csv"
)
# Clean dataset
cleaner = DataCleaner(df)
cleaned_data = cleaner.remove_duplicates()

# Create message length feature
cleaned_data["message_length"] = cleaned_data["message"].apply(len)

# Outlier analysis
analyzer = OutlierAnalyzer(cleaned_data)

outliers = analyzer.display_outliers()

print("\nTop 10 Outliers:")
print(
    outliers[
        ["label", "message_length"]
    ].head(10)
)