import re

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


stemmer = PorterStemmer()
stop_words = set(ENGLISH_STOP_WORDS)


def preprocess_text(text):
    # Return an empty string if the text is missing
    if text is None:
        return ""

    # Convert the text to lowercase
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Keep English letters and spaces only
    text = re.sub(r"[^a-z\s]", " ", text)

    # Split the text into words
    tokens = text.split()

    processed_tokens = []

    for token in tokens:
        if len(token) > 1 and token not in stop_words:
            stemmed_word = stemmer.stem(token)
            processed_tokens.append(stemmed_word)

    return " ".join(processed_tokens)
