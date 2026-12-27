import pickle
# Load the trained model
with open("models/best_model.pkl", "rb") as file:
    model = pickle.load(file)
    # Load the TF-IDF vectorizer
with open("models/tfidf_vectorizer.pkl", "rb") as file:
    tfidf = pickle.load(file)
print("SMS Spam Detection System")
while True:
    message = input("\nEnter an SMS message (or type 'exit' to quit): ")
    if message.lower() == "exit":
        print("Thank you!")
        break
    # Convert message into TF-IDF features
    message_tfidf = tfidf.transform([message])
    # Predict the result
    prediction = model.predict(message_tfidf)[0]
    if prediction == 1:
        print("Prediction: SPAM")
    else:
        print("Prediction: HAM")