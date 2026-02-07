from sklearn.feature_extraction.text import TfidfVectorizer

def create_tfidf_vectors(messages,ngram_range):
    tfidf = TfidfVectorizer(ngram_range=ngram_range)
    X = tfidf.fit_transform(messages)
    return X, tfidf
