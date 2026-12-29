"""MachineCare Streamlit Dashboard (deployed on Streamlit Community Cloud).

Uses simulated NASA C-MAPSS FD001 jet engine data and SAMPLE educational docs.
Reads API_BASE_URL and API_KEY from st.secrets (or environment variables locally).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="MachineCare — Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)

SAMPLE_CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "sample" / "test_fd001_replay_sample.csv"
FEATURE_COLS = [
    "op_setting_1",
    "op_setting_2",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]
STATUS_COLORS = {"healthy": "#16a34a", "warning": "#d97706", "critical": "#dc2626"}


def _get_config(key: str, default: str = "") -> str:
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:  # noqa: BLE001
        pass
    return os.getenv(key, default).strip()


API_BASE_URL = _get_config("API_BASE_URL", "http://localhost:8000").rstrip("/")
API_KEY = _get_config("API_KEY", "")
SESSION_PREDICT_LIMIT = int(_get_config("SESSION_PREDICT_LIMIT", "40"))
SESSION_ASK_LIMIT = int(_get_config("SESSION_ASK_LIMIT", "10"))


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "predict_count": 0,
        "ask_count": 0,
        "replay_running": False,
        "replay_index": 0,
        "replay_engine_id": None,
        "replay_history": [],
        "chat_history": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _friendly_error(resp: requests.Response) -> str:
    try:
        body = resp.json()
        msg = body.get("message") or body.get("detail")
        if msg:
            return f"HTTP {resp.status_code}: {msg}"
    except Exception:  # noqa: BLE001
        pass

    if resp.status_code == 401:
        return "HTTP 401: API key missing or invalid. Check Streamlit Secrets."
    if resp.status_code == 422:
        return "HTTP 422: Bad sensor input. Check that all 17 numeric values are finite."
    if resp.status_code == 429:
        return "HTTP 429: Rate or daily free-tier quota reached. Please wait and retry later."
    if resp.status_code == 503:
        return "HTTP 503: Service or database temporarily unavailable (it may be waking up). Retry shortly."
    return f"HTTP {resp.status_code}: Unexpected API error. Please try again."


def api_get(path: str, params: dict[str, Any] | None = None, timeout: int = 25, auth: bool = True):
    headers = {"X-API-Key": API_KEY} if (auth and API_KEY) else {}
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", headers=headers, params=params, timeout=timeout)
        if resp.status_code >= 400:
            return None, _friendly_error(resp)
        return resp.json(), None
    except requests.Timeout:
        return None, (
            "Request timed out. The API may be experiencing a Cloud Run cold start "
            "(min-instances=0). Please retry in a few seconds."
        )
    except requests.RequestException:
        return None, "Could not reach the MachineCare API. Verify API_BASE_URL and connectivity."


def api_post(path: str, payload: dict[str, Any], timeout: int = 30):
    headers = {"Content-Type": "application/json"}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", headers=headers, json=payload, timeout=timeout)
        if resp.status_code >= 400:
            return None, _friendly_error(resp)
        return resp.json(), None
    except requests.Timeout:
        return None, (
            "Request timed out. Cloud Run cold start or upstream latency may be occurring. "
            "Please try again."
        )
    except requests.RequestException:
        return None, "Could not reach the MachineCare API. Verify API_BASE_URL and connectivity."


@st.cache_data
def load_replay_sample() -> pd.DataFrame:
    if not SAMPLE_CSV_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(SAMPLE_CSV_PATH)


def render_contributions_chart(contributions: list[dict[str, Any]]) -> None:
    if not contributions:
        st.info("No contribution data available for this prediction.")
        return
    ordered = list(reversed(contributions))
    labels = [c["feature"] for c in ordered]
    values = [c["contribution"] for c in ordered]
    colors = ["#16a34a" if v >= 0 else "#dc2626" for v in values]
    hover = [
        f"{c.get('description', c['feature'])}<br>value={c['value']}<br>impact={c['contribution']:+.2f} cycles"
        for c in ordered
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertext=hover,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        title="Top Contributing Sensors (Built-in XGBoost TreeSHAP)",
        xaxis_title="Impact on Predicted RUL (cycles)",
        yaxis_title="",
        height=300,
        margin=dict(l=20, r=20, t=40, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_rul_trend_chart(history_df: pd.DataFrame, engine_id: int) -> None:
    fig = go.Figure()
    x_col = "cycle" if "cycle" in history_df.columns and history_df["cycle"].notna().all() else "step"
    if x_col == "step":
        history_df = history_df.copy()
        history_df["step"] = range(1, len(history_df) + 1)

    fig.add_trace(
        go.Scatter(
            x=history_df[x_col],
            y=history_df["predicted_rul"],
            mode="lines+markers",
            name="Predicted RUL",
            line=dict(color="#2563eb", width=2),
        )
    )
    fig.add_hline(y=50, line_dash="dash", line_color="#d97706", annotation_text="Warning (<= 50)")
    fig.add_hline(y=25, line_dash="dash", line_color="#dc2626", annotation_text="Critical Alert (<= 25)")
    fig.update_layout(
        title=f"Engine {engine_id} — Predicted RUL Trend",
        xaxis_title="Operating Cycle" if x_col == "cycle" else "Prediction Step",
        yaxis_title="Predicted RUL (cycles)",
        yaxis_range=[0, 130],
        height=320,
        margin=dict(l=20, r=20, t=40, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    _init_state()

    st.title("⚙️ MachineCare — Cloud Predictive Maintenance")
    st.warning(
        "**Simulated Data Notice:** All sensor readings and predictions use **NASA C-MAPSS FD001** "
        "(simulated jet engine run-to-failure data). Maintenance Q&A documents are **SAMPLE** educational files — "
        "not real engine procedures or certified safety limits."
    )

    with st.sidebar:
        st.header("System Status")
        if st.button("Check API Health"):
            data, err = api_get("/health", auth=False, timeout=25)
            if err:
                st.error(err)
            else:
                st.success(f"API: {data['status']} | DB: {data['database_status']}")
                st.caption(f"Model version: `{data['model_version']}`")
        else:
            st.caption(f"Target API: `{API_BASE_URL}`")

        st.divider()
        st.header("Session Free-Tier Guards")
        pred_left = max(0, SESSION_PREDICT_LIMIT - st.session_state.predict_count)
        ask_left = max(0, SESSION_ASK_LIMIT - st.session_state.ask_count)
        st.progress(min(1.0, st.session_state.predict_count / max(1, SESSION_PREDICT_LIMIT)))
        st.caption(f"Predictions left this session: **{pred_left} / {SESSION_PREDICT_LIMIT}**")
        st.progress(min(1.0, st.session_state.ask_count / max(1, SESSION_ASK_LIMIT)))
        st.caption(f"Chat questions left this session: **{ask_left} / {SESSION_ASK_LIMIT}**")

        st.divider()
        st.markdown(
            "**Health Thresholds (Model `v2`, cycles)**\n"
            "- 🟢 Healthy: `> 50`\n"
            "- 🟡 Warning: `26 – 50`\n"
            "- 🔴 Critical alert: `<= 25`\n"
            "*(True critical def: `RUL <= 20`; 5-cycle safety buffer)*"
        )

    tab_fleet, tab_detail, tab_history, tab_chat = st.tabs(
        ["Fleet Overview", "Engine Detail & Live Replay", "History", "Maintenance Chat"]
    )

    # ---- Tab 1: Fleet Overview ----
    with tab_fleet:
        st.subheader("Fleet Overview (Latest Persisted Predictions)")
        hist_data, err = api_get("/history", params={"limit": 100, "offset": 0}, timeout=25)
        if err:
            st.info(f"Live history unavailable: {err}")
        elif not hist_data or not hist_data.get("items"):
            st.info("No predictions logged yet. Use the **Engine Detail & Live Replay** tab to run predictions.")
        else:
            df = pd.DataFrame(hist_data["items"])
            df["created_at"] = pd.to_datetime(df["created_at"])
            latest = df.sort_values("created_at", ascending=False).groupby("engine_id", as_index=False).first()

            counts = latest["health_status"].value_counts()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Tracked Engines", int(len(latest)))
            c2.metric("Healthy (>50)", int(counts.get("healthy", 0)))
            c3.metric("Warning (26-50)", int(counts.get("warning", 0)))
            c4.metric("Critical Alert (<=25)", int(counts.get("critical", 0)))

            fig = go.Figure(
                go.Bar(
                    x=[f"Engine {eid}" for eid in latest["engine_id"]],
                    y=latest["predicted_rul"],
                    marker_color=[STATUS_COLORS.get(s, "#6b7280") for s in latest["health_status"]],
                    text=[f"{r:.1f} ({s})" for r, s in zip(latest["predicted_rul"], latest["health_status"])],
                    textposition="outside",
                )
            )
            fig.add_hline(y=50, line_dash="dash", line_color="#d97706")
            fig.add_hline(y=25, line_dash="dash", line_color="#dc2626")
            fig.update_layout(
                title="Latest Predicted RUL by Engine",
                yaxis_title="Predicted RUL (cycles)",
                yaxis_range=[0, 140],
                height=340,
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(
                latest[["engine_id", "cycle", "predicted_rul", "health_status", "model_version", "created_at"]],
                use_container_width=True,
                hide_index=True,
            )

    # ---- Tab 2: Engine Detail & Sensor Replay Simulator ----
    with tab_detail:
        st.subheader("Engine Detail & Sensor Replay Simulator")
        sample_df = load_replay_sample()
        if sample_df.empty:
            st.error("Replay sample CSV not found at data/sample/test_fd001_replay_sample.csv.")
        else:
            engine_ids = sorted(sample_df["engine_id"].unique().tolist())
            col_sel, col_spd, col_ctl = st.columns([2, 2, 3])
            with col_sel:
                selected_engine = st.selectbox("Select simulated test engine", engine_ids, index=0)
            if st.session_state.replay_engine_id != selected_engine:
                st.session_state.replay_engine_id = selected_engine
                st.session_state.replay_index = 0
                st.session_state.replay_history = []
                st.session_state.replay_running = False

            eng_df = sample_df[sample_df["engine_id"] == selected_engine].sort_values("cycle").reset_index(drop=True)
            with col_spd:
                speed_sec = st.slider(
                    "Replay delay (sec / reading)",
                    min_value=0.5,
                    max_value=3.0,
                    value=1.5,
                    step=0.5,
                    help="Slower speed protects your free-tier daily quota.",
                )
            with col_ctl:
                b1, b2, b3 = st.columns(3)
                if b1.button("▶️ Start", use_container_width=True):
                    st.session_state.replay_running = True
                if b2.button("⏹️ Stop", use_container_width=True):
                    st.session_state.replay_running = False
                if b3.button("🔄 Reset", use_container_width=True):
                    st.session_state.replay_running = False
                    st.session_state.replay_index = 0
                    st.session_state.replay_history = []
                    st.rerun()

            st.caption(
                f"Simulated engine **{selected_engine}**: showing reading "
                f"**{st.session_state.replay_index} / {len(eng_df)}** "
                f"(sampled from `test_FD001`, simulated data)."
            )

            # Single manual step button too
            step_once = st.button("Send Next Single Reading")

            should_send = step_once or st.session_state.replay_running
            if should_send:
                if st.session_state.predict_count >= SESSION_PREDICT_LIMIT:
                    st.session_state.replay_running = False
                    st.warning("Session prediction limit reached. Replay stopped to protect free-tier quota.")
                elif st.session_state.replay_index >= len(eng_df):
                    st.session_state.replay_running = False
                    st.success("Reached the end of this simulated engine's recorded cycles.")
                else:
                    idx = int(st.session_state.replay_index)
                    row = eng_df.iloc[idx]
                    start_hist = max(0, idx - 4)
                    recent_history = [
                        {col: float(eng_df.iloc[j][col]) for col in FEATURE_COLS}
                        for j in range(start_hist, idx)
                    ]
                    payload = {
                        "engine_id": int(row["engine_id"]),
                        "cycle": int(row["cycle"]),
                        "features": {col: float(row[col]) for col in FEATURE_COLS},
                        "recent_history": recent_history,
                    }
                    result, err = api_post("/predict", payload, timeout=25)
                    if err:
                        st.session_state.replay_running = False
                        st.error(err)
                    else:
                        st.session_state.predict_count += 1
                        st.session_state.replay_index += 1
                        st.session_state.replay_history.append(result)

            if st.session_state.replay_history:
                latest_pred = st.session_state.replay_history[-1]
                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted RUL", f"{latest_pred['predicted_rul']:.2f} cycles")
                m2.metric("Health Status", latest_pred["health_status"].upper())
                m3.metric("Model Version", latest_pred["model_version"])

                hist_df = pd.DataFrame(st.session_state.replay_history)
                left, right = st.columns(2)
                with left:
                    render_rul_trend_chart(hist_df, selected_engine)
                with right:
                    render_contributions_chart(latest_pred.get("top_contributions", []))
            else:
                st.info("Click **Start** or **Send Next Single Reading** to stream readings to `/predict`.")

            if st.session_state.replay_running:
                time.sleep(speed_sec)
                st.rerun()

    # ---- Tab 3: History ----
    with tab_history:
        st.subheader("Prediction History")
        f1, f2, f3 = st.columns(3)
        filter_engine = f1.number_input("Filter engine_id (0 = all)", min_value=0, value=0, step=1)
        limit = f2.selectbox("Rows per page", [10, 20, 50, 100], index=1)
        page = f3.number_input("Page", min_value=1, value=1, step=1)
        params: dict[str, Any] = {"limit": int(limit), "offset": int((page - 1) * limit)}
        if filter_engine > 0:
            params["engine_id"] = int(filter_engine)

        hist_data, err = api_get("/history", params=params, timeout=25)
        if err:
            st.error(err)
        elif hist_data:
            st.caption(f"Total matching records: **{hist_data['total']}**")
            items = hist_data.get("items", [])
            if items:
                hdf = pd.DataFrame(items)[
                    ["id", "engine_id", "cycle", "predicted_rul", "health_status", "model_version", "created_at"]
                ]
                st.dataframe(hdf, use_container_width=True, hide_index=True)
            else:
                st.info("No records match this filter.")

    # ---- Tab 4: Grounded RAG Chat ----
    with tab_chat:
        st.subheader("Maintenance Q&A (SAMPLE Documents Only)")
        st.caption(
            "Answers come strictly from retrieved chunks in **SAMPLE** educational documents. "
            "If unsupported, the assistant replies `not found`."
        )

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("sources"):
                    with st.expander(f"Sources ({len(msg['sources'])})"):
                        for i, src in enumerate(msg["sources"], start=1):
                            badge = "SAMPLE" if src.get("is_sample") else "DOC"
                            st.markdown(
                                f"**[Source {i}] ({badge})** `{src['source_file']}` — "
                                f"*{src.get('section') or 'General'}* (similarity: `{src['similarity']:.2f}`)\n\n"
                                f"> {src['excerpt']}"
                            )

        question = st.chat_input("Ask about FD001 sensors, health thresholds, or API errors...")
        if question:
            if st.session_state.ask_count >= SESSION_ASK_LIMIT:
                st.warning("Session chat limit reached to protect the free Gemini API quota.")
            else:
                st.session_state.chat_history.append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):
                    with st.spinner("Searching sample documents..."):
                        data, err = api_post("/ask", {"question": question}, timeout=30)
                    if err:
                        st.error(err)
                    else:
                        st.session_state.ask_count += 1
                        ans = data["answer"]
                        st.markdown(ans)
                        if data.get("note"):
                            st.caption(data["note"])
                        if data.get("sources"):
                            with st.expander(f"Sources ({len(data['sources'])})"):
                                for i, src in enumerate(data["sources"], start=1):
                                    badge = "SAMPLE" if src.get("is_sample") else "DOC"
                                    st.markdown(
                                        f"**[Source {i}] ({badge})** `{src['source_file']}` — "
                                        f"*{src.get('section') or 'General'}* (similarity: `{src['similarity']:.2f}`)\n\n"
                                        f"> {src['excerpt']}"
                                    )
                        st.session_state.chat_history.append(
                            {
                                "role": "assistant",
                                "content": ans,
                                "sources": data.get("sources", []),
                            }
                        )


if __name__ == "__main__":
    main()
