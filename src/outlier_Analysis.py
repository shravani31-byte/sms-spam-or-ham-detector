class OutlierAnalyzer:

    def __init__(self, data):
        self.data = data.copy()

    def calculate_iqr(self):

        Q1 = self.data["message_length"].quantile(0.25)
        Q3 = self.data["message_length"].quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        print("Q1:", Q1)
        print("Q3:", Q3)
        print("IQR:", IQR)
        print("Lower Bound:", lower_bound)
        print("Upper Bound:", upper_bound)

        return lower_bound, upper_bound

    def detect_outliers(self):

        lower_bound, upper_bound = self.calculate_iqr()

        outliers = self.data[
            (self.data["message_length"] < lower_bound) |
            (self.data["message_length"] > upper_bound)
        ]

        print("\nTotal Outliers:", len(outliers))

        print(
            "Outlier Percentage:",
            len(outliers) / len(self.data) * 100
        )

        return outliers

    def display_outliers(self):

        outliers = self.detect_outliers()

        return outliers.sort_values(
            by="message_length",
            ascending=False
        )