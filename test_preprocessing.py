import pandas as pd

from src.preprocessing import TextPreprocessor

data = pd.DataFrame({
    "message": [
        "WIN!!! A FREE IPHONE NOW!!!",
        "Hey, how are you? Call me later.",
        "Congratulations!!! You won 500 dollars."
    ]
})

preprocessor = TextPreprocessor(data)

for message in data["message"]:
    result = preprocessor.preprocess_text(message)

    print("\nOriginal:", message)
    print("Processed:", result)