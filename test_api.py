
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("TWELVE_DATA_API_KEY")

if not API_KEY:
    print("API Key tidak ditemukan!")
    exit()

url = "https://api.twelvedata.com/time_series"

params = {
    "symbol": "EUR/USD",
    "interval": "1min",
    "outputsize": 5,
    "apikey": API_KEY
}

try:
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    data = response.json()

    if "values" in data:
        print("Koneksi Twelve Data berhasil!")
        print("Pair:", data["meta"]["symbol"])
        print("\nData EUR/USD terbaru:")

        for candle in data["values"]:
            print(
                candle["datetime"],
                "| Open:", candle["open"],
                "| High:", candle["high"],
                "| Low:", candle["low"],
                "| Close:", candle["close"]
            )
    else:
        print("API Error:", data)

except requests.RequestException as error:
    print("Koneksi gagal:", error)
