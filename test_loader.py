from src.data_loader import DataLoader

# Create object
loader = DataLoader()

# Load dataset
df = loader.load_data()

# Display data
print(df.head())

# Display shape
print(df.shape)