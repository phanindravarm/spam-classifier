import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()

def clean_text(message):
    message = message.lower()
    message = message.translate(str.maketrans("", "", string.punctuation))

    word_tokens = word_tokenize(message)
    stop_words = set(stopwords.words('english'))

    filtered_words = [
    lemmatizer.lemmatize(word, pos='v')
    for word in word_tokens
    if word not in stop_words
]
    filtered_message = " ".join(filtered_words)
    return filtered_message
