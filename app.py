
from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots

from src.data import (
    load_market_data,
    load_live_market_data
)

from src.features import (
    build_features,
    make_learning_frame
)

from src.model import (
    train_models,
    load_saved_model,
    predict_latest
)

from src.storage import (
    save_prediction,
    read_predictions
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FOREX AI PRO",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background: #f4f7fb;
    color: #172033;
}

[data-testid="stHeader"] {
    background: rgba(244,247,251,.92);
}

[data-testid="stSidebar"] {
    background: #e8eef6;
}

[data-testid="stSidebar"] * {
    color: #26364d;
}

h1, h2, h3, h4 {
    color: #172033;
}

[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #dce5ef;
    padding: 14px;
    border-radius: 12px;
}

[data-testid="stMetric"] label {
    color: #52647b;
}

[data-testid="stMetricValue"] {
    color: #172033;
}

.hero {
    padding: 22px 26px;
    border-radius: 16px;
    background: linear-gradient(110deg,#e0efff,#e4f6f2);
    border: 1px solid #c7d9eb;
    margin-bottom: 18px;
}

.hero h1 {
    margin: 0;
    color: #17324f;
    font-size: 30px;
}

.hero p {
    margin: 7px 0 0;
    color: #48627b;
}

.muted {
    color: #64748b;
    font-size: 13px;
}

.signal {
    padding: 18px;
    border-radius: 12px;
    background: #ffffff;
    border: 1px solid #dce5ef;
    text-align: center;
}

.stButton button {
    border-radius: 9px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown("## 📈 FOREX AI PRO")
st.sidebar.caption("EUR/USD • AI Trading Analytics")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Market Data",
        "Train AI",
        "Backtesting",
        "Prediction Journal",
        "Learning Center"
    ]
)

st.sidebar.divider()

period = st.sidebar.selectbox(
    "Historical data",
    ["2y", "5y", "10y"],
    index=1
)

st.sidebar.caption("Data source: Twelve Data API")
st.sidebar.caption("Pair: EUR/USD")
st.sidebar.caption("Educational tool • Paper trading only")


# =========================================================
# DATA LOADING AND CACHE
# =========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def get_data(selected_period):
    return load_market_data(
        period=selected_period,
        interval="1day"
    )


@st.cache_data(ttl=60, show_spinner=False)
def get_live_data():
    return load_live_market_data()


def get_market_data():

    try:
        data = get_data(period)

        if data is None or data.empty:
            raise RuntimeError("Data historis kosong.")

        return data

    except Exception as exc:

        st.error(
            f"Gagal mengambil data historis: {exc}"
        )

        st.info(
            "Periksa koneksi internet, API Key, "
            "dan batas penggunaan akun Twelve Data."
        )

        st.stop()


def get_live_market():

    try:
        data = get_live_data()

        if data is None or data.empty:
            raise RuntimeError("Data live kosong.")

        return data

    except Exception as exc:

        st.warning(
            f"Data pasar 1 menit belum tersedia: {exc}"
        )

        return None


# =========================================================
# CANDLESTICK CHART
# =========================================================

def candle_chart(
    data,
    title="EUR/USD Candlestick"
):

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.72, 0.28],
        subplot_titles=(title, "RSI 14")
    )

    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data["open"],
            high=data["high"],
            low=data["low"],
            close=data["close"],
            name="EUR/USD"
        ),
        row=1,
        col=1
    )

    feat = build_features(data)

    fig.add_trace(
        go.Scatter(
            x=feat.index,
            y=feat["rsi_14"],
            name="RSI",
            line=dict(
                color="#eab308",
                width=1.4
            )
        ),
        row=2,
        col=1
    )

    fig.add_hline(
        y=70,
        line_dash="dot",
        line_color="#ef4444",
        row=2,
        col=1
    )

    fig.add_hline(
        y=30,
        line_dash="dot",
        line_color="#22c55e",
        row=2,
        col=1
    )

    fig.update_layout(
        template="plotly_white",
        height=590,
        margin=dict(
            l=10,
            r=10,
            t=45,
            b=10
        ),
        paper_bgcolor="#f4f7fb",
        plot_bgcolor="#ffffff",
        font=dict(color="#334155"),
        xaxis_rangeslider_visible=False,
        legend_orientation="h"
    )

    fig.update_yaxes(
        title_text="Price",
        row=1,
        col=1
    )

    fig.update_yaxes(
        title_text="RSI",
        range=[0, 100],
        row=2,
        col=1
    )

    return fig


# =========================================================
# AI PREDICTION CARD
# =========================================================

def show_prediction_card(result):

    signal = result["signal"]

    color = (
        "#22c55e"
        if signal == "BULLISH"
        else "#ef4444"
        if signal == "BEARISH"
        else "#eab308"
    )

    st.markdown(
        f"""
        <div class="signal">

            <div class="muted">
                AI DIRECTIONAL OUTLOOK
            </div>

            <h2 style="color:{color};margin:8px 0">
                {signal}
            </h2>

            <div style="color:#334155">
                P(up): {result['probability_up']:.1%}
                &nbsp; | &nbsp;
                P(down): {result['probability_down']:.1%}
            </div>

            <div class="muted" style="margin-top:8px">
                Model: {result['model_name']}
                • Candle: {result['date']}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    st.markdown(
        """
        <div class="hero">
            <h1>FOREX AI PRO</h1>
            <p>
                Intelligent EUR/USD market analytics
                & machine learning laboratory
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Historical daily data
    data = get_market_data()

    latest = data.iloc[-1]

    previous = (
        data.iloc[-2]
        if len(data) > 1
        else latest
    )

    change = (
        latest["close"] / previous["close"] - 1
    ) * 100

    st.subheader("Historical Market Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "EUR/USD Daily Close",
        f"{latest['close']:.5f}",
        f"{change:+.3f}%"
    )

    c2.metric(
        "Daily High",
        f"{latest['high']:.5f}"
    )

    c3.metric(
        "Daily Low",
        f"{latest['low']:.5f}"
    )

    c4.metric(
        "Historical Candles",
        f"{len(data):,}"
    )

    st.plotly_chart(
        candle_chart(
            data.tail(260),
            "EUR/USD Daily Candlestick"
        ),
        use_container_width=True
    )

    # Intraday market data
    st.divider()

    st.subheader("⚡ Live Market Monitoring")
    st.caption(
        "EUR/USD candle interval 1 menit dari Twelve Data. "
        "Pembaruan dilakukan saat data diminta atau halaman di-refresh."
    )

    if st.button(
        "🔄 Refresh Market Data",
        use_container_width=True
    ):

        get_live_data.clear()
        get_data.clear()

        st.rerun()

    live_data = get_live_market()

    if live_data is not None:

        live_latest = live_data.iloc[-1]

        live_previous = (
            live_data.iloc[-2]
            if len(live_data) > 1
            else live_latest
        )

        live_change = (
            live_latest["close"] /
            live_previous["close"] - 1
        ) * 100

        a, b, c, d = st.columns(4)

        a.metric(
            "Latest 1-Min Close",
            f"{live_latest['close']:.5f}",
            f"{live_change:+.3f}%"
        )

        b.metric(
            "1-Min High",
            f"{live_latest['high']:.5f}"
        )

        c.metric(
            "1-Min Low",
            f"{live_latest['low']:.5f}"
        )

        d.metric(
            "Available Candles",
            f"{len(live_data):,}"
        )

        st.caption(
            f"Timestamp candle terakhir: {live_data.index[-1]}"
        )

        st.plotly_chart(
            candle_chart(
                live_data.tail(180),
                "EUR/USD Intraday - 1 Minute"
            ),
            use_container_width=True
        )

    # AI prediction
    st.divider()

    bundle = load_saved_model()

    if bundle:

        st.subheader("Latest AI Outlook")

        try:

            result = predict_latest(
                data,
                bundle
            )

            show_prediction_card(result)

            st.caption(
                "Probabilitas merupakan estimasi model, "
                "bukan kepastian arah harga."
            )

        except Exception as exc:

            st.warning(
                f"Prediksi belum tersedia: {exc}"
            )

    else:

        st.info(
            "Model belum dilatih. "
            "Buka menu Train AI untuk melatih model pertama."
        )

    st.caption(
        "Data harian dan intraday berasal dari Twelve Data. "
        "Harga dapat berbeda dari harga broker."
    )


# =========================================================
# MARKET DATA
# =========================================================

elif page == "Market Data":

    st.title("Market Data Explorer")

    st.write(
        "Data historis pasangan EUR/USD "
        "dengan interval harian."
    )

    data = get_market_data()

    st.plotly_chart(
        candle_chart(data),
        use_container_width=True
    )

    st.subheader("Technical Indicators")

    feat = build_features(data).dropna()

    if not feat.empty:

        latest = feat.iloc[-1]

        a, b, c, d = st.columns(4)

        a.metric(
            "RSI 14",
            f"{latest['rsi_14']:.2f}"
        )

        b.metric(
            "MACD",
            f"{latest['macd']:.5f}"
        )

        c.metric(
            "EMA 20 Gap",
            f"{latest['ema_20_gap']:.2%}"
        )

        d.metric(
            "ATR %",
            f"{latest['atr_pct']:.2%}"
        )

    st.subheader("Recent Candles")

    st.dataframe(
        data.tail(30).sort_index(ascending=False),
        use_container_width=True
    )


# =========================================================
# TRAIN AI
# =========================================================

elif page == "Train AI":

    st.title("Train Machine Learning Models")

    st.write(
        "Pelatihan menggunakan 70% training, "
        "10% validasi pemilihan model, "
        "dan 20% testing kronologis."
    )

    st.warning(
        "Jangan menganggap hasil historis "
        "sebagai jaminan performa masa depan."
    )

    data = get_market_data()

    st.write(
        f"Dataset tersedia: {len(data):,} candles "
        f"| {data.index.min().date()} "
        f"sampai {data.index.max().date()}"
    )

    if st.button(
        "🚀 Train Random Forest + XGBoost",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Membuat fitur teknikal dan melatih model..."
        ):

            try:

                bundle = train_models(data)

                st.session_state["trained_bundle"] = bundle

                st.success(
                    f"Training selesai. "
                    f"Model terpilih: {bundle['model_name']}"
                )

            except Exception as exc:

                st.error(
                    f"Training gagal: {exc}"
                )

    bundle = (
        st.session_state.get("trained_bundle")
        or load_saved_model()
    )

    if bundle:

        st.subheader(
            f"Model Terpilih: {bundle['model_name']}"
        )

        rows = []

        for name, metrics in bundle["all_metrics"].items():

            rows.append({
                "Model": name,
                "Validation ROC-AUC": metrics["validation_auc"],
                "Selected": (
                    "Yes"
                    if metrics["selected"]
                    else "No"
                ),
                "Test Accuracy": metrics.get(
                    "accuracy",
                    float("nan")
                ),
                "Test Precision": metrics.get(
                    "precision",
                    float("nan")
                ),
                "Test Recall": metrics.get(
                    "recall",
                    float("nan")
                ),
                "Test F1": metrics.get(
                    "f1",
                    float("nan")
                ),
                "Test ROC-AUC": metrics.get(
                    "auc",
                    float("nan")
                )
            })

        st.dataframe(
            pd.DataFrame(rows)
            .set_index("Model")
            .style.format("{:.3f}"),
            use_container_width=True
        )

        metrics = bundle["metrics"]

        st.caption(
            f"Test period: {metrics['test_dates'][0]} "
            f"sampai {metrics['test_dates'][1]} "
            f"• {metrics['test_size']} samples"
        )

        st.write(
            "Confusion matrix "
            "(baris = aktual, kolom = prediksi; "
            "0 = turun, 1 = naik)"
        )

        st.dataframe(
            pd.DataFrame(
                metrics["confusion_matrix"],
                index=["Actual Down", "Actual Up"],
                columns=["Predicted Down", "Predicted Up"]
            )
        )

    else:

        st.info(
            "Belum ada model tersimpan. "
            "Jalankan training terlebih dahulu."
        )


# =========================================================
# BACKTESTING
# =========================================================

elif page == "Backtesting":

    st.title("Historical Backtesting")

    data = get_market_data()

    bundle = load_saved_model()

    if not bundle:

        st.warning(
            "Latih model terlebih dahulu melalui menu Train AI."
        )

    else:

        frame = make_learning_frame(data)

        features = frame[bundle["features"]]

        labels = frame["target"].astype(int)

        split = int(len(frame) * 0.80)

        X_test = features.iloc[split:]

        y_test = labels.iloc[split:]

        probs = bundle["model"].predict_proba(
            X_test
        )[:, 1]

        preds = (
            probs >= 0.5
        ).astype(int)

        next_candle_returns = (
            data["close"].shift(-1) /
            data["close"] - 1
        )

        returns = (
            next_candle_returns
            .reindex(X_test.index)
            .fillna(0)
        )

        strategy_returns = pd.Series(
            [
                r if p == 1 else -r
                for r, p in zip(returns, preds)
            ],
            index=X_test.index
        )

        equity = (
            1 + strategy_returns.fillna(0)
        ).cumprod()

        total_return = (
            equity.iloc[-1] - 1
            if len(equity)
            else 0
        )

        drawdown = (
            equity / equity.cummax() - 1
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Test Accuracy",
            f"{(preds == y_test).mean():.1%}"
        )

        c2.metric(
            "Simulated Cumulative Return",
            f"{total_return:.1%}"
        )

        c3.metric(
            "Maximum Drawdown",
            f"{drawdown.min():.1%}"
        )

        st.line_chart(
            equity.rename("Equity Curve")
        )

        st.caption(
            "Simulasi sederhana tanpa spread, komisi, "
            "slippage, swap, leverage, atau sizing posisi. "
            "Bukan hasil trading nyata."
        )

        st.subheader("Prediction vs Actual")

        compare = pd.DataFrame(
            {
                "Actual Direction": y_test,
                "Predicted Direction": preds,
                "P(up)": probs
            },
            index=X_test.index
        )

        st.dataframe(
            compare.tail(40).sort_index(ascending=False),
            use_container_width=True
        )


# =========================================================
# PREDICTION JOURNAL
# =========================================================

elif page == "Prediction Journal":

    st.title("Prediction Journal")

    data = get_market_data()

    bundle = load_saved_model()

    if bundle:

        if st.button(
            "Generate & Save Latest Prediction",
            type="primary"
        ):

            try:

                result = predict_latest(
                    data,
                    bundle
                )

                save_prediction(result)

                st.success(
                    "Prediksi berhasil disimpan ke jurnal lokal."
                )

                show_prediction_card(result)

            except Exception as exc:

                st.error(
                    f"Gagal membuat prediksi: {exc}"
                )

    else:

        st.info(
            "Latih model terlebih dahulu."
        )

    records = read_predictions()

    if records:

        journal = pd.DataFrame(
            records,
            columns=[
                "Created UTC",
                "Pair",
                "Model",
                "Signal",
                "P(up)",
                "Reference close",
                "Candle date"
            ]
        )

        st.dataframe(
            journal,
            use_container_width=True
        )

    else:

        st.caption(
            "Belum ada prediksi tersimpan."
        )


# =========================================================
# LEARNING CENTER
# =========================================================

elif page == "Learning Center":

    st.title("Learning Center")

    st.subheader("Apa yang Diprediksi?")

    st.write(
        "Model mengestimasi probabilitas bahwa candle "
        "harian EUR/USD berikutnya ditutup lebih tinggi "
        "daripada candle saat ini. Ini adalah klasifikasi "
        "arah, bukan target harga pasti."
    )

    st.subheader("Cara Membaca Sinyal")

    st.markdown("""
    - **BULLISH:** probabilitas naik minimal 55%.
    - **BEARISH:** probabilitas naik maksimal 45%.
    - **SIDEWAYS:** probabilitas berada di antara 45% dan 55%.

    Ambang tersebut hanya aturan tampilan sederhana.
    Probabilitas model perlu diuji kalibrasinya.
    """)

    st.subheader("Indikator yang Digunakan")

    st.markdown("""
    - RSI 14: momentum relatif.
    - MACD: perbedaan EMA 12 dan EMA 26.
    - EMA 10/20/50: tren jangka pendek hingga menengah.
    - Bollinger Bands: posisi dan lebar volatilitas.
    - ATR: estimasi rentang pergerakan.
    - Return dan rolling volatility: perubahan dan risiko historis.
    """)

    st.subheader("Sumber Data")

    st.markdown("""
    - Twelve Data API: sumber data EUR/USD.
    - Interval 1day: data historis untuk training AI.
    - Interval 1min: pemantauan pergerakan pasar terbaru.
    """)

    st.subheader("Batasan Penting")

    st.markdown("""
    1. Data 1 menit bukan data tick-by-tick.
    2. Pembaruan data bergantung pada API dan batas paket akun.
    3. Harga dapat berbeda dari harga broker.
    4. Forex memiliki spread, slippage, swap, dan biaya transaksi.
    5. Model dapat mengalami overfitting dan perubahan kondisi pasar.
    6. Backtest sederhana belum setara simulasi eksekusi broker.
    7. Jangan gunakan prediksi sebagai satu-satunya dasar keputusan keuangan.
    """)
