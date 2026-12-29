from config import INTERIM_DATA_PATH
class DataCleaner:
    def __init__(self, data):
        self.data=data.copy()

    def checking_missing_values(self):

        print("\nMissing Values:")
        print(self.data.isnull().sum())

    def check_duplicates(self):
         duplicates = self.data.duplicated().sum()

         print("\nDuplicate Records:", duplicates)

    def remove_duplicates(self):
         before = self.data.shape[0]

         self.data = self.data.drop_duplicates()

         after = self.data.shape[0]

         removed = before - after

         print("\nDuplicates Removed:", removed)
         print("Dataset Shape After Cleaning:", self.data.shape)

         return self.data
    
    def save_cleaned_data(self):
        INTERIM_DATA_PATH.mkdir(parents=True, exist_ok=True)

        file_path = INTERIM_DATA_PATH / "cleaned_data.csv"

        self.data.to_csv(file_path, index=False)
