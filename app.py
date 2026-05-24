import streamlit as st
import pandas as pd
import re
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="WhatsApp Dashboard", layout="wide")

# -----------------------------
# PREMIUM CSS STYLING
# -----------------------------
st.markdown("""
<style>

/* Background */
.main {
    background: linear-gradient(to right, #eef2f7, #f9fbfd);
}

/* Titles */
h1, h2, h3 {
    color: #0a2540;
}

/* KPI Cards */
.metric-card {
    background: linear-gradient(135deg, #1f77ff, #4facfe);
    padding: 25px;
    border-radius: 16px;
    box-shadow: 0px 6px 20px rgba(0,0,0,0.15);
    text-align: center;
    color: white;
    transition: transform 0.2s ease;
}
.metric-card:hover {
    transform: translateY(-5px);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a2540, #1f4e79);
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Inputs */
.stMultiSelect div, .stDateInput, .stTextInput input {
    background-color: white !important;
    border-radius: 8px !important;
}

/* Divider */
hr {
    border: none;
    height: 1px;
    background: #ddd;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load NLTK
# -----------------------------
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

# -----------------------------
# HEADER BANNER
# -----------------------------
st.markdown("""
<div style="background: linear-gradient(135deg, #1f77ff, #4facfe);
padding: 20px;
border-radius: 12px;
color: white;
text-align: center;
margin-bottom: 20px;">
<h2>📱 WhatsApp Sentiment Dashboard</h2>
<p>Analyze chat behavior, sentiment trends, and user engagement</p>
</div>
""", unsafe_allow_html=True)

# -----------------------------
# Load chat file
# -----------------------------
file_path = "_chat.txt"

with open(file_path, "r", encoding="utf-8") as file:
    chat_data = file.read()

# -----------------------------
# Parse chat
# -----------------------------
pattern = r'\[(\d{1,2}/\d{1,2}/\d{4},\s\d{1,2}:\d{2}:\d{2}\s[APM]+)\]\s([^:]+):\s(.*)'
messages = re.findall(pattern, chat_data)

df = pd.DataFrame(messages, columns=["datetime", "user", "message"])

# -----------------------------
# Clean Data
# -----------------------------
df['datetime'] = pd.to_datetime(df['datetime'], errors='coerce')

# -----------------------------
# Sentiment Analysis
# -----------------------------
df['sentiment'] = df['message'].apply(lambda x: sia.polarity_scores(x)['compound'])

df['sentiment_type'] = df['sentiment'].apply(
    lambda x: 'positive' if x > 0 else ('negative' if x < 0 else 'neutral')
)

# -----------------------------
# SIDEBAR (MODERN)
# -----------------------------
st.sidebar.markdown("## 🎛️ Dashboard Controls")
st.sidebar.markdown("Filter and explore your chat data")
st.sidebar.markdown("---")

# Date filter
min_date = df['datetime'].min()
max_date = df['datetime'].max()

start_date, end_date = st.sidebar.date_input(
    "📅 Select Date Range",
    [min_date, max_date]
)

# User filter
users = df['user'].unique()
selected_users = st.sidebar.multiselect(
    "👥 Select Users",
    users,
    default=users
)

# Sentiment filter
sentiments = ["positive", "neutral", "negative"]
selected_sentiments = st.sidebar.multiselect(
    "😊 Select Sentiment",
    sentiments,
    default=sentiments
)

# Keyword search
keyword = st.sidebar.text_input("🔍 Search keyword")

# -----------------------------
# Apply Filters
# -----------------------------
df_filtered = df.copy()

df_filtered = df_filtered[
    (df_filtered['datetime'].dt.date >= start_date) &
    (df_filtered['datetime'].dt.date <= end_date)
]

df_filtered = df_filtered[df_filtered['user'].isin(selected_users)]
df_filtered = df_filtered[df_filtered['sentiment_type'].isin(selected_sentiments)]

if keyword:
    df_filtered = df_filtered[
        df_filtered['message'].str.contains(keyword, case=False, na=False)
    ]

# -----------------------------
# KPI CARDS
# -----------------------------
st.subheader("📊 Overview")

col1, col2, col3 = st.columns(3)

col1.markdown(f"""
<div class="metric-card">
<h4>Total Messages</h4>
<h1>{len(df_filtered)}</h1>
</div>
""", unsafe_allow_html=True)

col2.markdown(f"""
<div class="metric-card">
<h4>😊 Positive</h4>
<h1>{len(df_filtered[df_filtered['sentiment_type']=="positive"])}</h1>
</div>
""", unsafe_allow_html=True)

col3.markdown(f"""
<div class="metric-card">
<h4>😡 Negative</h4>
<h1>{len(df_filtered[df_filtered['sentiment_type']=="negative"])}</h1>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# -----------------------------
# Sentiment Distribution
# -----------------------------
st.subheader("📈 Sentiment Distribution")
st.bar_chart(df_filtered['sentiment_type'].value_counts())

st.markdown("---")

# -----------------------------
# Sentiment Trend
# -----------------------------
st.subheader("📅 Sentiment Trend Over Time")

daily_sentiment = df_filtered.groupby(
    df_filtered['datetime'].dt.date
)['sentiment'].mean()

st.line_chart(daily_sentiment)

st.markdown("---")

# -----------------------------
# Top Users
# -----------------------------
st.subheader("👥 Most Active Users")

top_users = df_filtered['user'].value_counts().head(10)
st.bar_chart(top_users)

st.markdown("---")

# -----------------------------
# Data Table
# -----------------------------
st.subheader("📄 Chat Data")

st.dataframe(df_filtered.head(100))