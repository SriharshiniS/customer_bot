import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import os
print("Current Working Dir:", os.getcwd())
df = pd.read_csv("data.csv")

# Sentiment labeling
def get_sentiment(text):
    text = text.lower()
    if any(word in text for word in ["good","great","excellent","loved","satisfied"]):
        return "Positive"
    elif any(word in text for word in ["late","rude","failed","crashing","slow","damaged"]):
        return "Negative"
    else:
        return "Neutral"

df["Sentiment"] = df["Complaint"].apply(get_sentiment)

# Vectorizer
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Complaint"])

# Sentiment model
model_sentiment = LogisticRegression()
model_sentiment.fit(X, df["Sentiment"])

# Category model
model_category = LogisticRegression()
model_category.fit(X, df["Category"])

# Save
pickle.dump(model_sentiment, open("model_sentiment.pkl","wb"))
pickle.dump(model_category, open("model_category.pkl","wb"))
pickle.dump(vectorizer, open("vectorizer.pkl","wb"))

print("Advanced models trained!")