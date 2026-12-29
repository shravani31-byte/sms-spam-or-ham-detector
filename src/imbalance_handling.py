from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
class ImbalanceHandler:

    def __init__(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

    def random_oversampling(self):

        print("Before Oversampling:")
        print(self.y_train.value_counts())

        sampler = RandomOverSampler(random_state=42)

        X_resampled, y_resampled = sampler.fit_resample(
            self.X_train,
            self.y_train
        )

        print("\nAfter Oversampling:")
        print(y_resampled.value_counts())

        return X_resampled, y_resampled

    def random_undersampling(self):

        print("Before Undersampling:")
        print(self.y_train.value_counts())

        sampler = RandomUnderSampler(random_state=42)

        X_resampled, y_resampled = sampler.fit_resample(
            self.X_train,
            self.y_train
        )

        print("\nAfter Undersampling:")
        print(y_resampled.value_counts())

        return X_resampled, y_resampled
    def smote_oversampling(self):

        print("Before SMOTE:")
        print(self.y_train.value_counts())

        sampler = SMOTE(random_state=42)

        X_resampled, y_resampled = sampler.fit_resample(
        self.X_train,
        self.y_train
        )

        print("\nAfter SMOTE:")
        print(y_resampled.value_counts())

        return X_resampled, y_resampled