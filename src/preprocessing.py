import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


class TextPreprocessor:

    def __init__(self, data):

        self.data = data.copy()

        self.stop_words = set(stopwords.words("english"))

        self.lemmatizer = WordNetLemmatizer()

        self.stop_words = set(stopwords.words("english"))

        important_words = {"no", "not", "nor", "now"}
        self.stop_words = self.stop_words - important_words

    def lowercase_text(self, text):
        return text.lower()

    def remove_html_tags(self, text):
        clean_text = re.sub(r"<.*?>", "", text)
        return clean_text

    def remove_punctuation(self, text):
        clean_text = re.sub(r"[^\w\s]", "", text)
        return clean_text

    def remove_special_characters(self, text):
        clean_text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
        return clean_text

    def tokenize_text(self, text):
        tokens = nltk.word_tokenize(text)
        return tokens

    def remove_stopwords(self, tokens):
        filtered_tokens = [
            word for word in tokens
            if word not in self.stop_words
    ]

        return filtered_tokens

    def lemmatize_tokens(self, tokens):

        lemmatized_tokens = [
            self.lemmatizer.lemmatize(word)
            for word in tokens
    ]

        return lemmatized_tokens
    
    #NLP pipeline
    def preprocess_text(self, text):

    # Step 1: Lowercase
        text = self.lowercase_text(text)

    # Step 2: Remove punctuation
        text = self.remove_punctuation(text)

    # Step 3: Remove unwanted special characters
        text = self.remove_special_characters(text)

    # Step 4: Tokenization
        tokens = self.tokenize_text(text)

    # Step 5: Stopword removal
        tokens = self.remove_stopwords(tokens)

    # Step 6: Lemmatization
        tokens = self.lemmatize_tokens(tokens)

    # Convert tokens back into a sentence
        return " ".join(tokens)

    def preprocess_dataset(self):
        self.data["cleaned_message"] = (
        self.data["message"]
        .fillna("")
        .apply(self.preprocess_text)
        )

        print("Text preprocessing completed!")
        print("Dataset Shape:", self.data.shape)

        return self.data

