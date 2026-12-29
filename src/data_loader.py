from config import DATA_PATH
import pandas as pd
class DataLoader:
    def __init__(self):
        self.data=None

    def load_data(self):

        self.data=pd.read_csv(
            DATA_PATH,
            sep="\t",
            names=["label", "message"]
        )

        print("Dataset loaded successfully!")
        print("Dataset shape:", self.data.shape)

        return self.data