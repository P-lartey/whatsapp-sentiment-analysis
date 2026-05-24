import re
import pandas as pd

# Bracket format: [11/01/2024, 9:02:07 AM] Sender: message
BRACKET_PATTERN = re.compile(
    r"^\[(\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?::\d{2})?(?:\s?[APMapm]{2})?)\]\s([^:]+):\s(.*)$"
)

# Legacy format: 11/01/2024, 9:02 - Sender: message
LEGACY_PATTERN = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4},\s\d{1,2}:\d{2}(?::\d{2})?)\s-\s([^:]+):\s(.*)$"
)


def _normalize_line(line: str) -> str:
    """Strip invisible Unicode characters common in WhatsApp exports."""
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


if __name__ == "__main__":
    df = parse_chat("chat.txt")
    print(df.head())
    df.to_csv("outputs/parsed_chat.csv", index=False)
    print(f"Parsing completed. {len(df)} messages saved to outputs/parsed_chat.csv")
