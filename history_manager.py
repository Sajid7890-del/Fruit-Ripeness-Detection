"""
history_manager.py
--------------------
Manages persistent storage of prediction history in a local CSV file so that
records survive across Streamlit sessions/reruns (acts as a lightweight
"database" for the project, avoiding an external DB dependency).
"""

import os
import pandas as pd
from datetime import datetime

HISTORY_FILE = os.path.join(os.path.dirname(__file__), "..", "reports", "prediction_history.csv")
COLUMNS = ["id", "timestamp", "fruit", "ripeness", "confidence", "image_path", "source"]


def _ensure_file():
    os.makedirs(os.path.dirname(HISTORY_FILE), exist_ok=True)
    if not os.path.exists(HISTORY_FILE):
        pd.DataFrame(columns=COLUMNS).to_csv(HISTORY_FILE, index=False)


def add_record(fruit: str, ripeness: str, confidence: float,
                image_path: str = "", source: str = "upload") -> dict:
    """Append a new prediction record and return it as a dict."""
    _ensure_file()
    df = pd.read_csv(HISTORY_FILE)
    new_id = int(df["id"].max()) + 1 if len(df) else 1
    record = {
        "id": new_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fruit": fruit,
        "ripeness": ripeness,
        "confidence": round(float(confidence), 2),
        "image_path": image_path,
        "source": source,
    }
    df = pd.concat([df, pd.DataFrame([record])], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)
    return record


def get_history() -> pd.DataFrame:
    """Return the full prediction history as a DataFrame (empty if none)."""
    _ensure_file()
    return pd.read_csv(HISTORY_FILE)


def clear_history():
    """Wipe all stored prediction history."""
    _ensure_file()
    pd.DataFrame(columns=COLUMNS).to_csv(HISTORY_FILE, index=False)


def get_summary_stats() -> dict:
    """Aggregate stats used on the dashboard/history page."""
    df = get_history()
    if df.empty:
        return {"total": 0, "by_fruit": {}, "by_ripeness": {}, "avg_confidence": 0.0}
    return {
        "total": len(df),
        "by_fruit": df["fruit"].value_counts().to_dict(),
        "by_ripeness": df["ripeness"].value_counts().to_dict(),
        "avg_confidence": round(df["confidence"].mean(), 2),
    }
