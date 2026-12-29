class DataExploration:
    def __init__(self, data):
        self.data = data.copy()

# Display first few records
    def show_data(self):
        print("\nFirst Five Records:")
        print(self.data.head())

# Display dataset dimensions
    def dataset_info(self):
        print("\nDataset Shape:", self.data.shape)

        print("\nDataset Information:")
        print(self.data.info())

# Check missing values
    def missing_values(self):
        print("\nMissing Values:")
        print(self.data.isnull().sum())

# Check duplicate records
    def duplicate_records(self):
        print("\nDuplicate Records:")
        print(self.data.duplicated().sum())

# Analyse target distribution
    def class_distribution(self):
        print("\nClass Distribution:")
        print(self.data["label"].value_counts())

        print("\nClass Distribution Percentage:")
        print(
            self.data["label"].value_counts(normalize=True) * 100
        )

# Analyse message length
    def message_length_analysis(self):

        self.data["message_length"] = self.data["message"].apply(len)

        print("\nMessage Length Statistics:")
        print(self.data["message_length"].describe())

        print("\nAverage Message Length by Class:")
        print(
            self.data.groupby("label")["message_length"].mean()
        )
