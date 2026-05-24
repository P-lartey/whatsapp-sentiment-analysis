import re
import emoji
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

for resource in ("punkt", "punkt_tab", "stopwords"):
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

stop_words = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""

    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = emoji.demojize(text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    tokens = word_tokenize(text)
    filtered_tokens = [word for word in tokens if word not in stop_words and len(word) > 1]
    return " ".join(filtered_tokens)
