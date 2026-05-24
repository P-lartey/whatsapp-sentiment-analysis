-- Run against the whatsapp_sentiment database (created by Docker or manually).
-- psql -U postgres -d whatsapp_sentiment -f schema.sql

CREATE TABLE IF NOT EXISTS messages (
    id SERIAL PRIMARY KEY,
    timestamp TEXT,
    sender_name TEXT,
    message_text TEXT,
    cleaned_message TEXT,
    sentiment_label TEXT,
    confidence_score FLOAT
);

CREATE TABLE IF NOT EXISTS sentiment_results (
    id SERIAL PRIMARY KEY,
    message_id INTEGER REFERENCES messages(id),
    sentiment_label TEXT,
    confidence_score FLOAT
);

CREATE INDEX IF NOT EXISTS idx_sender ON messages(sender_name);
CREATE INDEX IF NOT EXISTS idx_timestamp ON messages(timestamp);
CREATE INDEX IF NOT EXISTS idx_sentiment ON messages(sentiment_label);
