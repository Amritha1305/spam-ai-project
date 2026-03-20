import pandas as pd
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

df = pd.read_csv("spam.csv")

# labels already correct
df['label'] = df['label'].map({'ham':0,'spam':1})

def clean(text):
    text = text.lower()
    return "".join([c for c in text if c not in string.punctuation])

df['message'] = df['message'].apply(clean)

X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2)

vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)

model = MultinomialNB()
model.fit(X_train, y_train)

pickle.dump(model, open("model.pkl","wb"))
pickle.dump(vectorizer, open("vectorizer.pkl","wb"))

print("Done ✅")