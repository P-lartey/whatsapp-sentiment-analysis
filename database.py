import os

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "yourpassword")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "whatsapp_sentiment")


def get_engine():
    return create_engine(
        f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )


def save_to_database(df: pd.DataFrame) -> bool:
    """Persist messages and sentiment rows. Returns True on success."""
    engine = get_engine()

    db_df = df.rename(
        columns={
            "sender": "sender_name",
            "message": "message_text",
        }
    )

    columns = [
        "timestamp",
        "sender_name",
        "message_text",
        "cleaned_message",
        "sentiment_label",
        "confidence_score",
    ]
    db_df = db_df[columns]

    try:
        with engine.begin() as connection:
            connection.execute(text("SELECT 1"))

        db_df.to_sql("messages", engine, if_exists="append", index=False)

        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO sentiment_results (message_id, sentiment_label, confidence_score)
                    SELECT id, sentiment_label, confidence_score
                    FROM messages
                    WHERE id NOT IN (SELECT message_id FROM sentiment_results WHERE message_id IS NOT NULL)
                    """
                )
            )

        print("Data inserted into PostgreSQL successfully.")
        return True
    except SQLAlchemyError as exc:
        print(f"Database save skipped: {exc}")
        print("CSV outputs are still available in outputs/.")
        return False
