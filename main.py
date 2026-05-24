from parser import parse_chat
from preprocess import clean_text
from sentiment import analyze_sentiment
from database import save_to_database


def run_pipeline(chat_file: str = "chat.txt") -> None:
    print("Parsing chat data...")
    df = parse_chat(chat_file)
    print(f"  Parsed {len(df)} messages from {len(df['sender'].unique())} senders.")

    print("Cleaning messages...")
    df["cleaned_message"] = df["message"].apply(clean_text)

    print("Analyzing sentiment...")
    results = df["cleaned_message"].apply(analyze_sentiment)
    df["sentiment_label"] = results.apply(lambda x: x[0])
    df["confidence_score"] = results.apply(lambda x: x[1])

    print("\nSample output:")
    print(df[["timestamp", "sender", "sentiment_label", "confidence_score"]].head())

    df.to_csv("outputs/parsed_chat.csv", index=False)
    df.to_csv("outputs/final_output.csv", index=False)
    print("\nSaved outputs/parsed_chat.csv and outputs/final_output.csv")

    summary = df["sentiment_label"].value_counts()
    print("\nSentiment summary:")
    print(summary.to_string())

    print("\nSaving to database (optional)...")
    save_to_database(df)
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    run_pipeline()
