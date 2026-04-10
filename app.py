import streamlit as st
import pandas as pd
from utils import predict, generate_wordcloud
import matplotlib.pyplot as plt

st.set_page_config(page_title="Customer Support AI", layout="wide")

st.title("🤖 Customer Support Chatbot + Complaint Intelligence")

# Load data
try:
    df = pd.read_csv("data.csv")
except:
    df = pd.DataFrame(columns=["Complaint","Category","Sentiment"])

# User input
user_input = st.text_input("Enter your complaint")

if st.button("Analyze"):

    sentiment, category = predict(user_input)

    # Save
    new_row = pd.DataFrame([[user_input, category, sentiment]],
                           columns=["Complaint","Category","Sentiment"])
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv("data.csv", index=False)

    # Chatbot response
    if sentiment == "Negative":
        st.error("⚠️ Sorry! We will resolve this soon.")
    elif sentiment == "Positive":
        st.success("😊 Thank you for your feedback!")
    else:
        st.info("👍 Thanks for sharing!")

    st.write(f"**Sentiment:** {sentiment}")
    st.write(f"**Category:** {category}")

# 📊 DASHBOARD
st.header("📊 Complaint Trends")

if len(df) > 0:

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Sentiment Distribution")
        st.bar_chart(df["Sentiment"].value_counts())

    with col2:
        st.subheader("Category Distribution")
        st.bar_chart(df["Category"].value_counts())

    # WordCloud
    st.subheader("🔥 Frequent Complaint Words")

    text = " ".join(df["Complaint"].astype(str))
    wc = generate_wordcloud(text)

    fig, ax = plt.subplots()
    ax.imshow(wc)
    ax.axis("off")
    st.pyplot(fig)