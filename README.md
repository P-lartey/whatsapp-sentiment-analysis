# WhatsApp Group Chat Sentiment Analysis System

A Python pipeline that parses exported WhatsApp group chats, cleans message text, scores sentiment with **VADER**, stores results in **PostgreSQL** (optional), and visualizes outcomes in a **Streamlit** dashboard.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [WhatsApp Export](#whatsapp-export)
- [Configuration](#configuration)
- [Running the Pipeline](#running-the-pipeline)
- [Database Setup (Optional)](#database-setup-optional)
- [Dashboard](#dashboard)
- [Outputs](#outputs)
- [How It Works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Technologies](#technologies)
- [License](#license)

---

## Overview

This project turns a raw WhatsApp `.txt` export into structured data and sentiment labels (**Positive**, **Negative**, **Neutral**) for every message. It is designed for group chat analytics—understanding overall mood, per-member tone, and message volume over time.

**Data flow:**

```text
WhatsApp Export (chat.txt)
        ↓
    parser.py          →  outputs/parsed_chat.csv
        ↓
   preprocess.py       →  tokenized, cleaned text
        ↓
   sentiment.py        →  VADER compound score + label
        ↓
     main.py           →  outputs/final_output.csv
        ↓
   database.py         →  PostgreSQL (optional)
        ↓
   dashboard.py        →  Streamlit visualizations
```

---

## Features

| Feature | Description |
|--------|-------------|
| **Chat parsing** | Supports bracket `[date, time] Sender: msg` and legacy `date, time - Sender: msg` formats |
| **Multiline messages** | Continuation lines are merged into a single message |
| **Text preprocessing** | Lowercasing, URL removal, emoji demojizing, stopword removal |
| **Sentiment analysis** | VADER compound score with configurable thresholds (±0.05) |
| **CSV export** | Parsed and final datasets for spreadsheets or BI tools |
| **PostgreSQL** | Optional persistence with indexed tables |
| **Dashboard** | Interactive Streamlit UI with charts and per-sender breakdown |

---

## Architecture

```mermaid
flowchart LR
    A[chat.txt] --> B[parser.py]
    B --> C[preprocess.py]
    C --> D[sentiment.py]
    D --> E[main.py]
    E --> F[final_output.csv]
    E --> G[(PostgreSQL)]
    F --> H[dashboard.py]
```

---

## Project Structure

```text
whatsapp-sentiment-analysis/
├── whatsapp_sentiment.py              # All-in-one script (code + terminal output + charts)
├── whatsapp_sentiment_analysis.ipynb  # Notebook: code + output + graphs per section (GitHub-friendly)
├── chat.txt                           # WhatsApp export (you provide, not in repo)
├── parser.py, preprocess.py, ...      # Modular pipeline (optional)
├── dashboard.py                       # Streamlit app
├── requirements.txt
└── outputs/
    ├── parsed_chat.csv
    ├── final_output.csv
    └── charts/
        ├── sentiment_distribution.png
        ├── sentiment_pie.png
        ├── top_senders.png
        ├── sentiment_trend_over_time.png
        └── active_users_positive_negative.png
```

---

## Prerequisites

- **Python 3.10+**
- **Git**
- **PostgreSQL** or **Docker Desktop** (optional, for database storage)
- A WhatsApp group chat exported **without media**

---

## Quick Start

```powershell
# 1. Clone the repository
git clone https://github.com/P-lartey/whatsapp-sentiment-analysis.git
cd whatsapp-sentiment-analysis

# 2. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place your WhatsApp export as chat.txt in the project root
#    (or copy sample_chat.txt to chat.txt to try the demo)

# 5. Run (choose one)
python whatsapp_sentiment.py                              # single file + terminal output + charts
jupyter notebook whatsapp_sentiment_analysis.ipynb          # code + output + graphs in each cell (recommended for GitHub)
streamlit run dashboard.py                                # interactive dashboard
```

### View on GitHub (code + output + graphs)

Open **`whatsapp_sentiment_analysis.ipynb`** on GitHub — each section shows the **code** and its **output** (tables and charts) directly beneath it.

---

## WhatsApp Export

1. Open the group chat in WhatsApp.
2. Tap **More options** → **Export chat**.
3. Choose **Without media**.
4. Save the file and rename it to `chat.txt`.
5. Place it in the project root folder.

The parser handles:

- Bracket format: `[15/11/2025, 7:19:22 PM] Bernard: Hello everyone`
- Legacy format: `15/11/2025, 19:19 - Bernard: Hello everyone`
- Multiline messages and common invisible Unicode characters from exports

---

## Configuration

Database credentials can be set via environment variables (defaults match `docker-compose.yml`):

| Variable | Default |
|----------|---------|
| `DB_USER` | `postgres` |
| `DB_PASSWORD` | `yourpassword` |
| `DB_HOST` | `localhost` |
| `DB_PORT` | `5432` |
| `DB_NAME` | `whatsapp_sentiment` |

Example (PowerShell):

```powershell
$env:DB_PASSWORD = "your_secure_password"
python main.py
```

---

## Running the Pipeline

```powershell
python main.py
```

Expected console output:

```text
Parsing chat data...
  Parsed N messages from M senders.
Cleaning messages...
Analyzing sentiment...
Saved outputs/parsed_chat.csv and outputs/final_output.csv
Sentiment summary:
...
Pipeline completed successfully.
```

If PostgreSQL is not running, the pipeline still completes and saves CSV files.

---

## Database Setup (Optional)

### Using Docker

```powershell
docker-compose up -d
```

Apply schema:

```powershell
docker exec -i whatsapp_postgres psql -U postgres -d whatsapp_sentiment -f /path/to/schema.sql
```

Or from host (if `psql` is installed):

```powershell
psql -U postgres -d whatsapp_sentiment -f schema.sql
```

### Tables

- **`messages`** — timestamp, sender, raw/cleaned text, sentiment label, score
- **`sentiment_results`** — normalized sentiment rows linked by `message_id`

---

## Dashboard

```powershell
streamlit run dashboard.py
```

The dashboard shows:

- Total message and sentiment counts (KPI cards)
- Sentiment distribution bar chart
- Top contributors by message volume
- Per-sender sentiment pie chart
- Recent messages table with scores

---

## Outputs

### `outputs/parsed_chat.csv`

| Column | Description |
|--------|-------------|
| `timestamp` | Message date/time from export |
| `sender` | Display name of sender |
| `message` | Raw message text |

### `outputs/final_output.csv`

All parsed columns plus:

| Column | Description |
|--------|-------------|
| `cleaned_message` | Preprocessed text used for scoring |
| `sentiment_label` | Positive / Negative / Neutral |
| `confidence_score` | VADER compound score (−1 to +1) |

---

## How It Works

### Parsing (`parser.py`)

Regular expressions match each new message line. Lines that do not match are appended to the previous message (multiline support).

### Preprocessing (`preprocess.py`)

1. Lowercase text  
2. Remove URLs  
3. Convert emojis to text (`emoji.demojize`)  
4. Remove non-alphabetic characters  
5. Tokenize with NLTK  
6. Remove English stopwords  

### Sentiment (`sentiment.py`)

[VADER](https://github.com/cjhutto/vaderSentiment) (`SentimentIntensityAnalyzer`) returns a **compound** score:

- `compound >= 0.05` → **Positive**
- `compound <= -0.05` → **Negative**
- Otherwise → **Neutral**

Empty or fully stripped messages default to **Neutral** with score `0.0`.

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `FileNotFoundError: chat.txt` | Export chat and rename to `chat.txt` in project root |
| Zero messages parsed | Check export format; ensure bracket or dash format |
| NLTK errors | Run `python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"` |
| Database connection failed | Start Docker/PostgreSQL or ignore—CSVs still generate |
| Port 5432 in use | Change port mapping in `docker-compose.yml` |

---

## Technologies

- **Python** — Core language  
- **Pandas** — Data manipulation  
- **NLTK** — Tokenization and stopwords  
- **VADER Sentiment** — Lexicon-based sentiment  
- **SQLAlchemy + psycopg2** — PostgreSQL ORM  
- **Streamlit + Plotly** — Interactive dashboard  
- **Docker** — Containerized PostgreSQL  

---

## License

MIT License — feel free to use and modify for personal or educational projects.

---

## Author

Built for analyzing WhatsApp group chat dynamics with NLP. Contributions and issues are welcome via GitHub.
