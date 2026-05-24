"""Generate whatsapp_sentiment_analysis.ipynb with code + output sections."""

import nbformat as nbf

nb = nbf.v4.new_notebook()

cells = []

cells.append(nbf.v4.new_markdown_cell(
    "# WhatsApp Group Chat Sentiment Analysis\n\n"
    "Each section below runs **code** and shows **output** (tables, stats, graphs) directly beneath it.\n\n"
    "**Requirements:** Place your export as `chat.txt` in the project folder, then run all cells."
))

cells.append(nbf.v4.new_code_cell(
    "# Setup: imports and paths\n"
    "import re\n"
    "from pathlib import Path\n\n"
    "import emoji\n"
    "import matplotlib.pyplot as plt\n"
    "import nltk\n"
    "import pandas as pd\n"
    "from nltk.corpus import stopwords\n"
    "from nltk.tokenize import word_tokenize\n"
    "from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer\n\n"
    "for r in ('punkt', 'punkt_tab', 'stopwords'):\n"
    "    try:\n"
    "        nltk.download(r, quiet=True)\n"
    "    except Exception:\n"
    "        pass\n\n"
    "CHAT_FILE = 'chat.txt' if Path('chat.txt').exists() else 'sample_chat.txt'\n"
    "OUTPUT_DIR = Path('outputs')\n"
    "CHART_DIR = OUTPUT_DIR / 'charts'\n"
    "OUTPUT_DIR.mkdir(exist_ok=True)\n"
    "CHART_DIR.mkdir(exist_ok=True)\n\n"
    "plt.style.use('seaborn-v0_8-whitegrid')\n"
    "print(f'Chat file : {CHAT_FILE}')\n"
    "print(f'Output dir: {OUTPUT_DIR.resolve()}')"
))

cells.append(nbf.v4.new_markdown_cell("## 1. Parse WhatsApp Chat"))

cells.append(nbf.v4.new_code_cell(
    "BRACKET = re.compile(\n"
    "    r'^\\[(\\d{1,2}/\\d{1,2}/\\d{2,4},\\s\\d{1,2}:\\d{2}(?::\\d{2})?(?:\\s?[APMapm]{2})?)\\]\\s([^:]+):\\s(.*)$'\n"
    ")\n"
    "LEGACY = re.compile(\n"
    "    r'^(\\d{1,2}/\\d{1,2}/\\d{2,4},\\s\\d{1,2}:\\d{2}(?::\\d{2})?)\\s-\\s([^:]+):\\s(.*)$'\n"
    ")\n\n"
    "def norm(line):\n"
    "    line = line.strip('\\ufeff\\u200e\\u200f')\n"
    "    return line.replace('\\u202f', ' ').replace('\\xa0', ' ').strip()\n\n"
    "def parse_chat(path):\n"
    "    rows, cur = [], None\n"
    "    with open(path, encoding='utf-8') as f:\n"
    "        for raw in f:\n"
    "            line = norm(raw)\n"
    "            if not line:\n"
    "                continue\n"
    "            m = BRACKET.match(line) or LEGACY.match(line)\n"
    "            if m:\n"
    "                if cur:\n"
    "                    rows.append(cur)\n"
    "                cur = list(m.groups())\n"
    "            elif cur:\n"
    "                cur[2] += ' ' + line\n"
    "    if cur:\n"
    "        rows.append(cur)\n"
    "    return pd.DataFrame(rows, columns=['timestamp', 'sender', 'message'])\n\n"
    "df = parse_chat(CHAT_FILE)\n"
    "print(f'Messages parsed : {len(df):,}')\n"
    "print(f'Unique senders  : {df[\"sender\"].nunique():,}')\n"
    "df.head()"
))

cells.append(nbf.v4.new_markdown_cell("## 2. Preprocess & Clean Text"))

cells.append(nbf.v4.new_code_cell(
    "STOP = set(stopwords.words('english'))\n\n"
    "def clean_text(text):\n"
    "    if not isinstance(text, str) or not text.strip():\n"
    "        return ''\n"
    "    text = re.sub(r'http\\S+', '', text.lower())\n"
    "    text = emoji.demojize(text)\n"
    "    text = re.sub(r'[^a-zA-Z\\s]', ' ', text)\n"
    "    tokens = [w for w in word_tokenize(text) if w not in STOP and len(w) > 1]\n"
    "    return ' '.join(tokens)\n\n"
    "df['cleaned_message'] = df['message'].apply(clean_text)\n"
    "print('Sample cleaned messages:')\n"
    "df[['sender', 'message', 'cleaned_message']].head()"
))

cells.append(nbf.v4.new_markdown_cell("## 3. Sentiment Analysis (VADER)"))

cells.append(nbf.v4.new_code_cell(
    "analyzer = SentimentIntensityAnalyzer()\n\n"
    "def analyze(text):\n"
    "    if not text or not text.strip():\n"
    "        return 'Neutral', 0.0\n"
    "    c = analyzer.polarity_scores(text)['compound']\n"
    "    if c >= 0.05:\n"
    "        return 'Positive', c\n"
    "    if c <= -0.05:\n"
    "        return 'Negative', c\n"
    "    return 'Neutral', c\n\n"
    "res = df['cleaned_message'].apply(analyze)\n"
    "df['sentiment_label'] = res.apply(lambda x: x[0])\n"
    "df['confidence_score'] = res.apply(lambda x: x[1])\n\n"
    "print('Sentiment counts:')\n"
    "print(df['sentiment_label'].value_counts())\n"
    "df[['timestamp', 'sender', 'sentiment_label', 'confidence_score']].head(10)"
))

cells.append(nbf.v4.new_markdown_cell("## 4. Graph — Sentiment Distribution (Bar Chart)"))

cells.append(nbf.v4.new_code_cell(
    "counts = df['sentiment_label'].value_counts()\n"
    "colors = {'Positive': '#2ecc71', 'Negative': '#e74c3c', 'Neutral': '#95a5a6'}\n"
    "bar_colors = [colors.get(x, '#3498db') for x in counts.index]\n\n"
    "fig, ax = plt.subplots(figsize=(8, 5))\n"
    "counts.plot(kind='bar', color=bar_colors, ax=ax, edgecolor='white')\n"
    "ax.set_title('Sentiment Distribution', fontsize=14, fontweight='bold')\n"
    "ax.set_xlabel('Sentiment')\n"
    "ax.set_ylabel('Message Count')\n"
    "ax.set_xticklabels(counts.index, rotation=0)\n"
    "for i, v in enumerate(counts.values):\n"
    "    ax.text(i, v + max(counts) * 0.01, str(v), ha='center', fontweight='bold')\n"
    "plt.tight_layout()\n"
    "path = CHART_DIR / 'sentiment_distribution.png'\n"
    "plt.savefig(path, dpi=120)\n"
    "plt.show()\n"
    "print(f'Saved: {path}')"
))

cells.append(nbf.v4.new_markdown_cell("## 5. Graph — Sentiment Pie Chart"))

cells.append(nbf.v4.new_code_cell(
    "fig, ax = plt.subplots(figsize=(7, 7))\n"
    "wedges, texts, autotexts = ax.pie(\n"
    "    counts.values, labels=counts.index, autopct='%1.1f%%',\n"
    "    colors=[colors.get(x, '#3498db') for x in counts.index],\n"
    "    startangle=90, explode=[0.03] * len(counts)\n"
    ")\n"
    "ax.set_title('Sentiment Share', fontsize=14, fontweight='bold')\n"
    "plt.tight_layout()\n"
    "path = CHART_DIR / 'sentiment_pie.png'\n"
    "plt.savefig(path, dpi=120)\n"
    "plt.show()\n"
    "print(f'Saved: {path}')"
))

cells.append(nbf.v4.new_markdown_cell("## 6. Graph — Top 10 Most Active Senders"))

cells.append(nbf.v4.new_code_cell(
    "top = df['sender'].value_counts().head(10)\n"
    "fig, ax = plt.subplots(figsize=(10, 6))\n"
    "top.sort_values().plot(kind='barh', ax=ax, color='#3498db', edgecolor='white')\n"
    "ax.set_title('Top 10 Most Active Senders', fontsize=14, fontweight='bold')\n"
    "ax.set_xlabel('Messages')\n"
    "plt.tight_layout()\n"
    "path = CHART_DIR / 'top_senders.png'\n"
    "plt.savefig(path, dpi=120)\n"
    "plt.show()\n"
    "print(f'Saved: {path}')"
))

cells.append(nbf.v4.new_markdown_cell("## 7. Graph — Sentiment Trend Over Time"))

cells.append(nbf.v4.new_code_cell(
    "tmp = df.copy()\n"
    "tmp['date'] = pd.to_datetime(tmp['timestamp'], dayfirst=True, errors='coerce')\n"
    "daily = tmp.dropna(subset=['date']).groupby([tmp['date'].dt.date, 'sentiment_label']).size().unstack(fill_value=0)\n"
    "daily.index = pd.to_datetime(daily.index)\n"
    "daily = daily.sort_index().resample('W').sum()\n\n"
    "fig, ax = plt.subplots(figsize=(12, 5))\n"
    "for col in ['Positive', 'Neutral', 'Negative']:\n"
    "    if col in daily.columns:\n"
    "        ax.plot(daily.index, daily[col], label=col, linewidth=2, color=colors.get(col))\n"
    "ax.set_title('Weekly Sentiment Trend', fontsize=14, fontweight='bold')\n"
    "ax.set_xlabel('Week')\n"
    "ax.set_ylabel('Messages')\n"
    "ax.legend()\n"
    "plt.xticks(rotation=45)\n"
    "plt.tight_layout()\n"
    "path = CHART_DIR / 'sentiment_trend_over_time.png'\n"
    "plt.savefig(path, dpi=120)\n"
    "plt.show()\n"
    "print(f'Saved: {path}')"
))

cells.append(nbf.v4.new_markdown_cell("## 8. Graph — Active Users: Positive vs Negative"))

cells.append(nbf.v4.new_code_cell(
    "user_sent = df.groupby('sender')['sentiment_label'].value_counts().unstack(fill_value=0)\n"
    "for col in ['Positive', 'Negative']:\n"
    "    if col not in user_sent.columns:\n"
    "        user_sent[col] = 0\n"
    "user_sent['total'] = user_sent.sum(axis=1)\n"
    "active = user_sent[user_sent['total'] >= 10].nlargest(15, 'total')\n\n"
    "fig, ax = plt.subplots(figsize=(12, 6))\n"
    "x = range(len(active))\n"
    "w = 0.35\n"
    "ax.bar([i - w/2 for i in x], active['Positive'], width=w, label='Positive', color='#2ecc71')\n"
    "ax.bar([i + w/2 for i in x], active['Negative'], width=w, label='Negative', color='#e74c3c')\n"
    "ax.set_xticks(list(x))\n"
    "ax.set_xticklabels([str(s)[:25] for s in active.index], rotation=45, ha='right')\n"
    "ax.set_title('Top Active Users — Positive vs Negative Messages', fontsize=14, fontweight='bold')\n"
    "ax.set_ylabel('Count')\n"
    "ax.legend()\n"
    "plt.tight_layout()\n"
    "path = CHART_DIR / 'active_users_positive_negative.png'\n"
    "plt.savefig(path, dpi=120)\n"
    "plt.show()\n"
    "print(f'Saved: {path}')"
))

cells.append(nbf.v4.new_markdown_cell("## 9. Save Output Files"))

cells.append(nbf.v4.new_code_cell(
    "df.to_csv(OUTPUT_DIR / 'parsed_chat.csv', index=False)\n"
    "df.to_csv(OUTPUT_DIR / 'final_output.csv', index=False)\n"
    "print('Saved outputs/parsed_chat.csv')\n"
    "print('Saved outputs/final_output.csv')\n"
    "print('\\nChart files in outputs/charts/:')\n"
    "for p in sorted(CHART_DIR.glob('*.png')):\n"
    "    print(' ', p)"
))

nb.cells = cells
nbf.write(nb, "whatsapp_sentiment_analysis.ipynb")
print("Created whatsapp_sentiment_analysis.ipynb")
