from pathlib import Path
import sqlite3
from datetime import datetime, timezone

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "forex_ai.db"

def init_db():
    DB_PATH.parent.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                pair TEXT NOT NULL,
                model_name TEXT NOT NULL,
                signal TEXT NOT NULL,
                probability_up REAL NOT NULL,
                reference_close REAL NOT NULL,
                candle_date TEXT NOT NULL
            )
        """)
        conn.commit()

def save_prediction(result: dict):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO predictions
            (created_at, pair, model_name, signal, probability_up, reference_close, candle_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            datetime.now(timezone.utc).isoformat(),
            "EUR/USD",
            result["model_name"],
            result["signal"],
            result["probability_up"],
            result["close"],
            result["date"],
        ))
        conn.commit()

def read_predictions(limit: int = 100):
    init_db()
    with sqlite3.connect(DB_PATH) as conn:
        return conn.execute("""
            SELECT created_at, pair, model_name, signal, probability_up,
                   reference_close, candle_date
            FROM predictions ORDER BY id DESC LIMIT ?
        """, (limit,)).fetchall()
