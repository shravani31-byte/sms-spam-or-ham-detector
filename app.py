import streamlit as st
import pickle
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="SMS Spam Detection",
    page_icon="📩",
    layout="centered"
)

# Load trained model and TF-IDF vectorizer
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model():
    with open(BASE_DIR / "models" / "best_model.pkl", "rb") as file:
        model = pickle.load(file)

    with open(BASE_DIR / "models" / "tfidf_vectorizer.pkl", "rb") as file:
        tfidf = pickle.load(file)

    return model, tfidf

model, tfidf = load_model()

# Application heading
st.title("📩 SMS Spam Detection System")

st.write(
    "Enter an SMS message below to check whether "
    "it is Spam or Ham."
)

# Input message
message = st.text_area(
    "Enter your SMS message:",
    placeholder="Type your message here..."
)

# Prediction button
if st.button("Check Message"):
    if message.strip() == "":
        st.warning("Please enter a message first.")

    else:
        message_tfidf = tfidf.transform([message])
        prediction = model.predict(message_tfidf)[0]

        if prediction == 1:
            st.error("🚨 This message is SPAM!")
        else:
            st.success("✅ This message is HAM (Not Spam).")

st.divider()

st.caption("Powered by Machine Learning | TF-IDF + SVM")
