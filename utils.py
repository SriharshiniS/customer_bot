import pickle
from wordcloud import WordCloud

model_sentiment = pickle.load(open("model_sentiment.pkl", "rb"))
model_category = pickle.load(open("model_category.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))


def predict(text):
    vec = vectorizer.transform([text])
    sentiment = model_sentiment.predict(vec)[0]
    category = model_category.predict(vec)[0]
    return sentiment, category


# ✅ FIXED WORDCLOUD FUNCTION
def generate_wordcloud(text):
    if not text or text.strip() == "":
        text = "no data available"

    wc = WordCloud(width=800, height=400, background_color="white").generate(text)
    return wc