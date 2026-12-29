from src.data_loader import DataLoader
from src.data_cleaner import DataCleaner

# Load dataset
loader = DataLoader()
df = loader.load_data()

# Create cleaner object
cleaner = DataCleaner(df)

# Check missing values
cleaner.checking_missing_values()

# Check duplicates
cleaner.check_duplicates()

# Remove duplicates
cleaned_data = cleaner.remove_duplicates()

print("\nCleaned Dataset:")
print(cleaned_data.head())