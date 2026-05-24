"""
WhatsApp Group Chat Sentiment Analysis — All-in-one script
Run:  python whatsapp_sentiment.py
"""

import os
import re
import sys
from pathlib import Path

# Fix emoji/Unicode printing on Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import emoji
import matplotlib.pyplot as plt
import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# ---------------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------------
CHAT_FILE = "chat.txt"
OUTPUT_DIR = Path("outputs")
CHART_DIR = OUTPUT_DIR / "charts"
OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

SENTIMENT_COLORS = {"Positive": "#2ecc71", "Negative": "#e74c3c", "Neutral": "#95a5a6"}

# ---------------------------------------------------------------------------
# 1. PARSE WHATSAPP CHAT
# ---------------------------------------------------------------------------
BRACKET_PATTERN = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APMapm]{2})?)\]\s([^:]+):\s(.*)$"
)
LEGACY_PATTERN = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?::\d{2})?)\s-\s([^:]+):\s(.*)$"
)


def _normalize_line(line: str) -> str:
    line = line.strip("\ufeff\u200e\u200f\u202a\u202b\u202c\u202d\u202e")
    line = line.replace("\u202f", " ").replace("\xa0", " ")
    if line.startswith("\u200e"):
        line = line[1:]
    return line.strip()


def parse_chat(file_path: str) -> pd.DataFrame:
    messages = []
    current_message = None

    with open(file_path, encoding="utf-8") as file:
        for raw_line in file:
            line = _normalize_line(raw_line)
            if not line:
                continue

            match = BRACKET_PATTERN.match(line) or LEGACY_PATTERN.match(line)

            if match:
                if current_message:
                    messages.append(current_message)
                timestamp, sender, message = match.groups()
                current_message = [timestamp.strip(), sender.strip(), message.strip()]
            elif current_message:
                current_message[2] += " " + line

        if current_message:
            messages.append(current_message)

    return pd.DataFrame(messages, columns=["timestamp", "sender", "message"])


# ---------------------------------------------------------------------------
# 2. PREPROCESS TEXT
# ---------------------------------------------------------------------------
for resource in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

STOP_WORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = emoji.demojize(text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = word_tokenize(text)
    filtered = [w for w in tokens if w not in STOP_WORDS and len(w) > 1]
    return " ".join(filtered)


# ---------------------------------------------------------------------------
# 3. SENTIMENT ANALYSIS (VADER)
# ---------------------------------------------------------------------------
ANALYZER = SentimentIntensityAnalyzer()


def analyze_sentiment(text: str) -> tuple[str, float]:
    if not text or not text.strip():
        return "Neutral", 0.0
    compound = ANALYZER.polarity_scores(text)["compound"]
    if compound >= 0.05:
        return "Positive", compound
    if compound <= -0.05:
        return "Negative", compound
    return "Neutral", compound


def _save_charts(df: pd.DataFrame) -> None:
    """Generate and save all analysis charts."""
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")

    counts = df["sentiment_label"].value_counts()
    bar_colors = [SENTIMENT_COLORS.get(x, "#3498db") for x in counts.index]

    # 1. Bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.plot(kind="bar", color=bar_colors, ax=ax, edgecolor="white")
    ax.set_title("Sentiment Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Message Count")
    ax.set_xticklabels(counts.index, rotation=0)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "sentiment_distribution.png", dpi=120)
    plt.close()

    # 2. Pie chart
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        colors=bar_colors,
        startangle=90,
    )
    ax.set_title("Sentiment Share", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "sentiment_pie.png", dpi=120)
    plt.close()

    # 3. Top senders
    top = df["sender"].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(10, 6))
    top.sort_values().plot(kind="barh", ax=ax, color="#3498db")
    ax.set_title("Top 10 Most Active Senders", fontsize=14, fontweight="bold")
    ax.set_xlabel("Messages")
    plt.tight_layout()
    plt.savefig(CHART_DIR / "top_senders.png", dpi=120)
    plt.close()

    # 4. Trend over time
    df_copy = df.copy()
    df_copy["date"] = pd.to_datetime(df_copy["timestamp"], dayfirst=True, errors="coerce")
    daily = (
        df_copy.dropna(subset=["date"])
        .groupby([df_copy["date"].dt.date, "sentiment_label"])
        .size()
        .unstack(fill_value=0)
    )
    daily.index = pd.to_datetime(daily.index)
    daily = daily.sort_index().resample("W").sum()
    fig, ax = plt.subplots(figsize=(12, 5))
    for col in ["Positive", "Neutral", "Negative"]:
        if col in daily.columns:
            ax.plot(daily.index, daily[col], label=col, linewidth=2, color=SENTIMENT_COLORS.get(col))
    ax.set_title("Weekly Sentiment Trend", fontsize=14, fontweight="bold")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(CHART_DIR / "sentiment_trend_over_time.png", dpi=120)
    plt.close()

    # 5. Active users positive vs negative
    user_sent = df.groupby("sender")["sentiment_label"].value_counts().unstack(fill_value=0)
    for col in ["Positive", "Negative"]:
        if col not in user_sent.columns:
            user_sent[col] = 0
    user_sent["total"] = user_sent.sum(axis=1)
    active = user_sent[user_sent["total"] >= 10].nlargest(15, "total")
    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(active))
    w = 0.35
    ax.bar([i - w / 2 for i in x], active["Positive"], width=w, label="Positive", color="#2ecc71")
    ax.bar([i + w / 2 for i in x], active["Negative"], width=w, label="Negative", color="#e74c3c")
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(s)[:25] for s in active.index], rotation=45, ha="right")
    ax.set_title("Top Active Users — Positive vs Negative", fontsize=14, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(CHART_DIR / "active_users_positive_negative.png", dpi=120)
    plt.close()


def _safe_table(frame: pd.DataFrame) -> str:
    """Return table text safe for Windows console."""
    text = frame.to_string(index=False)
    try:
        text.encode(sys.stdout.encoding or "utf-8")
        return text
    except (UnicodeEncodeError, LookupError):
        return text.encode("ascii", errors="replace").decode("ascii")


# ---------------------------------------------------------------------------
# 4. RUN PIPELINE & PRINT OUTPUT
# ---------------------------------------------------------------------------
def run(chat_file: str = CHAT_FILE) -> pd.DataFrame:
    divider = "=" * 60

    print(divider)
    print("WHATSAPP SENTIMENT ANALYSIS")
    print(divider)

    if not os.path.exists(chat_file):
        print(f"\nERROR: '{chat_file}' not found.")
        print("Export your WhatsApp chat (without media) and save it as chat.txt")
        return pd.DataFrame()

    # --- Parse ---
    print("\n[1] PARSING CHAT")
    print("-" * 40)
    df = parse_chat(chat_file)
    print(f"Messages parsed : {len(df):,}")
    print(f"Unique senders  : {df['sender'].nunique():,}")
    print("\nFirst 5 parsed messages:")
    print(_safe_table(df.head()))

    parsed_path = OUTPUT_DIR / "parsed_chat.csv"
    df.to_csv(parsed_path, index=False)
    print(f"\nSaved -> {parsed_path}")

    # --- Preprocess ---
    print(f"\n[2] CLEANING MESSAGES")
    print("-" * 40)
    df["cleaned_message"] = df["message"].apply(clean_text)
    print("\nFirst 5 cleaned messages:")
    print(_safe_table(df[["sender", "cleaned_message"]].head()))

    # --- Sentiment ---
    print(f"\n[3] SENTIMENT ANALYSIS")
    print("-" * 40)
    results = df["cleaned_message"].apply(analyze_sentiment)
    df["sentiment_label"] = results.apply(lambda x: x[0])
    df["confidence_score"] = results.apply(lambda x: x[1])

    print("\nFirst 10 results:")
    display_cols = ["timestamp", "sender", "sentiment_label", "confidence_score"]
    print(_safe_table(df[display_cols].head(10)))

    # --- Summary ---
    print(f"\n[4] SENTIMENT SUMMARY")
    print("-" * 40)
    summary = df["sentiment_label"].value_counts()
    total = len(df)
    for label, count in summary.items():
        pct = 100 * count / total
        bar = "#" * int(pct / 2)
        print(f"  {label:8} {count:5,}  ({pct:5.1f}%)  {bar}")

    print(f"\n[5] TOP 5 MOST ACTIVE SENDERS")
    print("-" * 40)
    top = df["sender"].value_counts().head(5)
    for sender, count in top.items():
        print(f"  {sender[:40]:40} {count:4,} messages")

    # --- Charts ---
    print(f"\n[6] GENERATING GRAPHS")
    print("-" * 40)
    _save_charts(df)
    for chart in sorted(CHART_DIR.glob("*.png")):
        print(f"  {chart}")

    # --- Save final ---
    final_path = OUTPUT_DIR / "final_output.csv"
    df.to_csv(final_path, index=False)
    print(f"\n[7] FILES SAVED")
    print("-" * 40)
    print(f"  {parsed_path}")
    print(f"  {final_path}")
    print(f"  {CHART_DIR}/ (5 chart images)")

    print(f"\n{divider}")
    print("DONE — open the CSV files in outputs/ for full results.")
    print(divider)

    return df


if __name__ == "__main__":
    run()
