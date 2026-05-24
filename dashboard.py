import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="WhatsApp Sentiment Dashboard", layout="wide")

df = pd.read_csv("outputs/final_output.csv")

st.title("WhatsApp Sentiment Dashboard")
st.caption(f"Analyzing {len(df):,} messages from {df['sender'].nunique()} participants")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Messages", f"{len(df):,}")
col2.metric("Positive", f"{(df['sentiment_label'] == 'Positive').sum():,}")
col3.metric("Negative", f"{(df['sentiment_label'] == 'Negative').sum():,}")
col4.metric("Neutral", f"{(df['sentiment_label'] == 'Neutral').sum():,}")

sentiment_counts = df["sentiment_label"].value_counts().reset_index()
sentiment_counts.columns = ["Sentiment", "Count"]

fig = px.bar(
    sentiment_counts,
    x="Sentiment",
    y="Count",
    color="Sentiment",
    title="Sentiment Distribution",
    color_discrete_map={"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#95a5a6"},
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Top Contributors")
top_senders = df["sender"].value_counts().head(10).reset_index()
top_senders.columns = ["Sender", "Messages"]
st.bar_chart(top_senders.set_index("Sender"))

st.subheader("Sentiment by Sender")
sender_sentiment = (
    df.groupby(["sender", "sentiment_label"])
    .size()
    .reset_index(name="count")
)
selected_sender = st.selectbox("Select sender", sorted(df["sender"].unique()))
filtered = sender_sentiment[sender_sentiment["sender"] == selected_sender]
if not filtered.empty:
    fig2 = px.pie(filtered, names="sentiment_label", values="count", title=f"Sentiment for {selected_sender}")
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Recent Messages")
st.dataframe(
    df[["timestamp", "sender", "message", "sentiment_label", "confidence_score"]].tail(50),
    use_container_width=True,
)
