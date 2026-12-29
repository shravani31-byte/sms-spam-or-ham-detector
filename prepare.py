from src.data_loader import DataLoader
from src.data_cleaner import DataCleaner

# Load raw dataset
loader = DataLoader()
df = loader.load_data()

# Clean dataset
cleaner = DataCleaner(df)

cleaner.checking_missing_values()
cleaner.check_duplicates()

cleaner.remove_duplicates()

# Save cleaned dataset
cleaner.save_cleaned_data()