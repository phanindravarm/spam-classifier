import pandas as pd
from sklearn.model_selection import train_test_split
from app.preprocessing import clean_text
from app.vectorization import create_tfidf_vectors
from app.model import train_model, evaluate_model
import pickle

df = pd.read_csv("data/spam.csv", encoding="latin-1")
df = df[['v1', 'v2']]
df.columns = ['label', 'message']
df['clean_message'] = df['message'].apply(clean_text)
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
x, tfidf = create_tfidf_vectors(df['clean_message'],ngram_range=(1,2))
y = df['label_num']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model = train_model(x_train, y_train)

evaluate_model(model, x_test, y_test)

with open("./models/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("./models/tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)
