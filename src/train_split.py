from sklearn.model_selection import train_test_split


class TrainTestSplit:

    def __init__(self, data):
        self.data = data.copy()

    def split_data(self):

        X = self.data["cleaned_message"].fillna("")
        y = self.data["label"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=y
        )

        print("Training Data Shape:", X_train.shape)
        print("Testing Data Shape:", X_test.shape)

        print("\nTraining Class Distribution:")
        print(y_train.value_counts())

        print("\nTesting Class Distribution:")
        print(y_test.value_counts())

        return X_train, X_test, y_train, y_test