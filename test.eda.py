from src.data_loader import DataLoader
from src.data_exploration import DataExploration

# Load dataset
loader = DataLoader()
df = loader.load_data()

# Create EDA object
eda = DataExploration(df)

# Perform EDA
eda.show_data()
eda.dataset_info()
eda.missing_values()
eda.duplicate_records()
eda.class_distribution()
eda.message_length_analysis()