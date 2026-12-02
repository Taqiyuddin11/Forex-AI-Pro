
from __future__ import annotations

import os
import requests
import pandas as pd

from dotenv import load_dotenv

# Memuat API Key dari file .env
load_dotenv()

API_KEY = os.getenv("TWELVE_DATA_API_KEY")
BASE_URL = "https://api.twelvedata.com/time_series"

PAIR = "EUR/USD"


def fetch_candles(
    interval: str = "1day",
    outputsize: int = 5000
) -> pd.DataFrame:
    """
    Mengambil data candle EUR/USD dari Twelve Data.
    """

    if not API_KEY:
        raise RuntimeError(
            "API Key Twelve Data tidak ditemukan. "
            "Pastikan TWELVE_DATA_API_KEY sudah diatur di file .env."
        )

    params = {
        "symbol": PAIR,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": API_KEY,
        "format": "JSON",
    }

    try:
        response = requests.get(
            BASE_URL,
            params=params,
            timeout=30
        )

        response.raise_for_status()
        result = response.json()

    except requests.exceptions.Timeout:
        raise RuntimeError(
            "Koneksi ke Twelve Data mengalami timeout."
        )

    except requests.exceptions.RequestException as exc:
        raise RuntimeError(
            f"Gagal menghubungi Twelve Data: {exc}"
        )

    # Memeriksa respons API
    if "values" not in result:
        message = result.get(
            "message",
            result.get("status", "Respons API tidak valid.")
        )

        raise RuntimeError(
            f"Twelve Data API error: {message}"
        )

    data = pd.DataFrame(result["values"])

    if data.empty:
        raise RuntimeError(
            "Twelve Data tidak mengembalikan data candle."
        )

    # Mengubah datetime menjadi index
    data["datetime"] = pd.to_datetime(
        data["datetime"],
        errors="coerce"
    )

    data = data.set_index("datetime")

    # Kolom harga
    required_columns = [
        "open",
        "high",
        "low",
        "close"
    ]

    for column in required_columns:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Data volume bisa tidak tersedia untuk pasangan forex
    if "volume" not in data.columns:
        data["volume"] = 0.0
    else:
        data["volume"] = pd.to_numeric(
            data["volume"],
            errors="coerce"
        ).fillna(0)

    # Membersihkan data
    data = data[
        required_columns + ["volume"]
    ].dropna(subset=required_columns)

    data = data[
        ~data.index.duplicated(keep="last")
    ]

    data = data.sort_index()

    if data.empty:
        raise RuntimeError(
            "Data candle tidak valid setelah proses pembersihan."
        )

    return data


def load_market_data(
    period: str = "5y",
    interval: str = "1d"
) -> pd.DataFrame:
    """
    Mengambil data historis EUR/USD untuk kebutuhan AI.
    """

    interval_map = {
        "1d": "1day",
        "1day": "1day",
        "1min": "1min",
    }

    api_interval = interval_map.get(
        interval,
        interval
    )

    data = fetch_candles(
        interval=api_interval,
        outputsize=5000
    )

    # Filter berdasarkan periode yang dipilih
    years_map = {
        "2y": 2,
        "5y": 5,
        "10y": 10,
    }

    years = years_map.get(period, 5)

    latest_date = data.index.max()

    start_date = (
        latest_date - pd.DateOffset(years=years)
    )

    data = data[
        data.index >= start_date
    ]

    if data.empty:
        raise RuntimeError(
            "Data historis kosong untuk periode tersebut."
        )

    return data


def load_live_market_data() -> pd.DataFrame:
    """
    Mengambil candle EUR/USD interval 1 menit.
    Digunakan untuk pemantauan pasar terbaru.
    """

    return fetch_candles(
        interval="1min",
        outputsize=300
    )
