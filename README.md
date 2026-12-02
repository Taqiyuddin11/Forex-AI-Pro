# FOREX AI PRO — EUR/USD Learning Edition

Aplikasi edukasi untuk eksplorasi data Forex, indikator teknikal, machine learning, backtesting sederhana, dan jurnal prediksi. Tidak terhubung ke broker dan tidak mengeksekusi transaksi.

## Fitur
- Data historis EUR/USD (`EURUSD=X`) dari Yahoo Finance
- Candlestick dan RSI interaktif
- Feature engineering: returns, EMA gaps, RSI, MACD, Bollinger Bands, ATR, volatility
- Random Forest dan XGBoost
- Evaluasi kronologis 80/20
- Prediksi arah candle berikutnya
- Backtesting edukatif sederhana
- SQLite prediction journal

## Persyaratan
- macOS
- Python 3.12 direkomendasikan
- Koneksi internet saat mengambil data

## Instalasi di Mac

Buka Terminal, masuk ke folder proyek, lalu jalankan:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika Mac menggunakan Apple Silicon (M1/M2/M3/M4), paket Python umumnya tersedia untuk arsitektur ARM64. Jika instalasi XGBoost gagal, coba:
```bash
brew install libomp
pip install xgboost
```

## Menjalankan aplikasi

```bash
streamlit run app.py
```

Browser biasanya terbuka di:
`http://localhost:8501`

Untuk menghentikan aplikasi: tekan `Control + C` di Terminal.

## Alur penggunaan
1. Buka Overview untuk melihat harga dan grafik.
2. Buka Market Data untuk memeriksa indikator.
3. Buka Train AI lalu klik tombol training.
4. Buka Backtesting untuk melihat hasil pada periode test.
5. Buka Prediction Journal untuk menyimpan prediksi terbaru.
6. Gunakan Learning Center untuk memahami metode dan batasan.

## Catatan metodologi
- Label target bernilai 1 jika close candle berikutnya lebih tinggi dari close saat ini.
- Fitur pada candle t hanya menggunakan informasi yang tersedia sampai candle t.
- Data dibagi secara kronologis: 80% awal untuk training, 20% akhir untuk testing.
- Tidak ada random shuffle pada pembagian data.
- Backtesting pada aplikasi merupakan ilustrasi sederhana. Return proxy belum memasukkan spread, komisi, slippage, swap, leverage, dan aturan eksekusi.
- Data Yahoo Finance dapat tertunda, berubah, atau tidak tersedia sementara.
- Akurasi historis tidak menjamin prediksi masa depan.

## Struktur folder

```text
FOREX_AI_PRO/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   ├── model.py
│   └── storage.py
├── data/
└── models/
```
