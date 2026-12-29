import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
ARTIFACTS_DIR = Path("artifacts")
CATALOG_PATH = ARTIFACTS_DIR / "catalog.json"
EMBEDDINGS_PATH = ARTIFACTS_DIR / "similarity_embeddings.npy"
MODEL_PATH = ARTIFACTS_DIR / "popularity_classifier.joblib"
PROCESSED_PARQUET = Path("data/processed/processed_tracks.parquet")
PROCESSED_CSV = Path("data/processed/processed_tracks.csv")

AUDIO_KEYS = [
    "danceability",
    "energy",
    "valence",
    "acousticness",
    "instrumentalness",
    "liveness",
    "speechiness",
]

st.set_page_config(
    page_title="Spotify ML Pipeline Dashboard",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top left, #161d2b 0%, #0c0f16 55%, #090b10 100%);
        }
        header[data-testid="stHeader"] {
            background: transparent;
        }
        .block-container {
            padding-top: 3.8rem !important;
            padding-bottom: 2rem;
            max-width: 1380px;
        }
        .top-bar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 14px 18px;
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            background: rgba(22, 27, 38, 0.85);
            margin-top: 0.5rem;
            margin-bottom: 14px;
        }
        .brand-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #f4f7fb;
            margin: 0;
        }
        .brand-sub {
            font-size: 0.82rem;
            color: #9aa6b8;
            margin: 2px 0 0 0;
        }
        .pill-group {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .pill-ok {
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            color: #4ade80;
            background: rgba(34, 197, 94, 0.14);
            border: 1px solid rgba(74, 222, 128, 0.35);
        }
        .pill-local {
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            color: #38bdf8;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.35);
        }
        .pill-model {
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 0.8rem;
            color: #dbe4f0;
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.12);
        }
        .panel-card {
            background: rgba(22, 27, 38, 0.88);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 14px;
        }
        .kpi-card {
            background: rgba(22, 27, 38, 0.92);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 12px;
            padding: 14px 16px;
            min-height: 102px;
        }
        .kpi-label {
            font-size: 0.78rem;
            color: #9aa6b8;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 1.35rem;
            font-weight: 700;
            color: #f8fafc;
            line-height: 1.2;
        }
        .kpi-meta {
            font-size: 0.8rem;
            color: #8b97a8;
            margin-top: 6px;
        }
        .badge-high {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 8px;
            font-size: 0.95rem;
            font-weight: 700;
            color: #4ade80;
            background: rgba(34, 197, 94, 0.16);
            border: 1px solid rgba(74, 222, 128, 0.35);
        }
        .badge-std {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 8px;
            font-size: 0.95rem;
            font-weight: 700;
            color: #fbbf24;
            background: rgba(245, 158, 11, 0.16);
            border: 1px solid rgba(251, 191, 36, 0.35);
        }
        .rec-row {
            display: grid;
            grid-template-columns: 44px 1.2fr 1.6fr 0.9fr 1.1fr 0.7fr 1.3fr;
            align-items: center;
            gap: 10px;
            padding: 10px 12px;
            border-top: 1px solid rgba(255,255,255,0.06);
            font-size: 0.88rem;
        }
        .rec-head {
            border-top: none;
            color: #94a3b8;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(255,255,255,0.03);
            border-radius: 10px 10px 0 0;
        }
        .bar-track {
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: rgba(255,255,255,0.1);
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #22c55e, #4ade80);
        }
        div.stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #ff4b5c, #ff6b6b);
            border: none;
            color: #ffffff;
            font-weight: 600;
            border-radius: 10px;
            height: 2.75rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_catalog() -> list[dict]:
    if not CATALOG_PATH.exists():
        return []
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


@st.cache_resource
def load_local_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@st.cache_data
def load_local_embeddings():
    return np.load(EMBEDDINGS_PATH) if EMBEDDINGS_PATH.exists() else None


@st.cache_data
def load_audio_lookup() -> dict[str, dict[str, float]]:
    df = None
    if PROCESSED_PARQUET.exists():
        try:
            df = pd.read_parquet(PROCESSED_PARQUET)
        except Exception:
            df = None
    if df is None and PROCESSED_CSV.exists():
        df = pd.read_csv(PROCESSED_CSV)
    if df is None or "track_id" not in df.columns:
        return {}

    available = [c for c in AUDIO_KEYS if c in df.columns]
    if not available:
        return {}

    sub = df[["track_id"] + available].drop_duplicates(subset=["track_id"])
    return {
        str(row["track_id"]): {k: float(row.get(k, 0.0) or 0.0) for k in AUDIO_KEYS}
        for row in sub.to_dict(orient="records")
    }


def check_api_health() -> bool:
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        return r.status_code == 200
    except Exception:
        return False


def get_similar_tracks(track_id: str, top_k: int, catalog: list[dict], api_online: bool) -> list[dict]:
    if api_online:
        try:
            resp = requests.get(
                f"{API_BASE_URL}/similar",
                params={"track_id": track_id, "top_k": top_k},
                timeout=8,
            )
            if resp.status_code == 200:
                return resp.json().get("recommendations", [])
        except Exception:
            pass

    embeddings = load_local_embeddings()
    if embeddings is None or not catalog:
        raise RuntimeError("Neither FastAPI nor local similarity artifacts are available.")

    idx_map = {row["track_id"]: i for i, row in enumerate(catalog)}
    if track_id not in idx_map:
        raise KeyError(f"track_id '{track_id}' not found in catalog.")

    idx = idx_map[track_id]
    scores = embeddings @ embeddings[idx]
    results = []
    for i in np.argsort(-scores):
        if int(i) == idx:
            continue
        item = dict(catalog[int(i)])
        item["similarity"] = float(scores[int(i)])
        results.append(item)
        if len(results) >= top_k:
            break
    return results


def predict_popularity(payload: dict, api_online: bool) -> dict:
    if api_online:
        try:
            resp = requests.post(f"{API_BASE_URL}/predict-popularity", json=payload, timeout=8)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass

    model = load_local_model()
    if model is None:
        raise RuntimeError("Neither FastAPI nor local popularity model artifact is available.")

    row = pd.DataFrame(
        [
            {
                "danceability": payload["danceability"],
                "energy": payload["energy"],
                "valence": payload["valence"],
                "tempo": payload["tempo"],
                "acousticness": payload["acousticness"],
                "instrumentalness": payload["instrumentalness"],
                "liveness": payload["liveness"],
                "speechiness": payload["speechiness"],
                "loudness": payload["loudness"],
                "duration_ms": payload["duration_ms"],
                "text_meta": f"{payload['track_genre']} {payload['primary_artist']}",
            }
        ]
    )
    prob = float(model.predict_proba(row)[0, 1])
    return {"high_popularity_probability": prob, "is_high_popularity": prob >= 0.5}


def render_predictor(
    prefix: str,
    api_online: bool,
    default_genre: str = "pop",
    default_artist: str = "Unknown",
    button_label: str = "🔮 Predict Popularity",
    cols: int = 2,
    show_inline_result: bool = False,
) -> dict | None:
    if cols == 3:
        c1, c2, c3 = st.columns(3)
        with c1:
            danceability = st.slider("Danceability", 0.0, 1.0, 0.65, 0.01, key=f"{prefix}_dance")
            energy = st.slider("Energy", 0.0, 1.0, 0.72, 0.01, key=f"{prefix}_energy")
            valence = st.slider("Valence (Mood)", 0.0, 1.0, 0.55, 0.01, key=f"{prefix}_valence")
            acousticness = st.slider("Acousticness", 0.0, 1.0, 0.12, 0.01, key=f"{prefix}_acoustic")
        with c2:
            instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0, 0.01, key=f"{prefix}_inst")
            liveness = st.slider("Liveness", 0.0, 1.0, 0.15, 0.01, key=f"{prefix}_live")
            speechiness = st.slider("Speechiness", 0.0, 1.0, 0.06, 0.01, key=f"{prefix}_speech")
            loudness = st.number_input("Loudness (dB)", value=-6.0, step=0.5, key=f"{prefix}_loud")
        with c3:
            tempo = st.number_input("Tempo (BPM)", value=120.0, step=1.0, key=f"{prefix}_tempo")
            duration_ms = st.number_input("Duration (ms)", value=200000, step=1000, key=f"{prefix}_dur")
            track_genre = st.text_input("Genre", value=default_genre, key=f"{prefix}_genre")
            primary_artist = st.text_input("Primary Artist", value=default_artist, key=f"{prefix}_artist")
    else:
        s1, s2 = st.columns(2)
        with s1:
            danceability = st.slider("Danceability", 0.0, 1.0, 0.65, 0.01, key=f"{prefix}_dance")
            valence = st.slider("Valence (Mood)", 0.0, 1.0, 0.55, 0.01, key=f"{prefix}_valence")
            instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0, 0.01, key=f"{prefix}_inst")
            speechiness = st.slider("Speechiness", 0.0, 1.0, 0.06, 0.01, key=f"{prefix}_speech")
        with s2:
            energy = st.slider("Energy", 0.0, 1.0, 0.72, 0.01, key=f"{prefix}_energy")
            acousticness = st.slider("Acousticness", 0.0, 1.0, 0.12, 0.01, key=f"{prefix}_acoustic")
            liveness = st.slider("Liveness", 0.0, 1.0, 0.15, 0.01, key=f"{prefix}_live")
            loudness = st.number_input("Loudness (dB)", value=-6.0, step=0.5, key=f"{prefix}_loud")

        m1, m2 = st.columns(2)
        with m1:
            tempo = st.number_input("Tempo (BPM)", value=120.0, step=1.0, key=f"{prefix}_tempo")
            track_genre = st.text_input("Genre", value=default_genre, key=f"{prefix}_genre")
        with m2:
            duration_ms = st.number_input("Duration (ms)", value=200000, step=1000, key=f"{prefix}_dur")
            primary_artist = st.text_input("Primary Artist", value=default_artist, key=f"{prefix}_artist")

    button_type = "primary" if prefix == "pred" else "secondary"
    if st.button(button_label, type=button_type, use_container_width=True, key=f"{prefix}_btn"):
        payload = {
            "danceability": danceability,
            "energy": energy,
            "valence": valence,
            "tempo": tempo,
            "acousticness": acousticness,
            "instrumentalness": instrumentalness,
            "liveness": liveness,
            "speechiness": speechiness,
            "loudness": loudness,
            "duration_ms": int(duration_ms),
            "track_genre": track_genre,
            "primary_artist": primary_artist,
        }
        try:
            result = predict_popularity(payload, api_online=api_online)
        except Exception as exc:
            st.error(str(exc))
            return None

        st.session_state.pred_result = result
        if show_inline_result:
            prob = float(result.get("high_popularity_probability", 0.0))
            is_high = bool(result.get("is_high_popularity", False))
            pct = max(0, min(100, int(round(prob * 100))))
            st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
            st.progress(pct / 100.0)
            if is_high:
                st.success(f"**High Popularity** — {prob * 100:.1f}% probability (popularity ≥ 65)")
            else:
                st.info(f"**Standard Tier** — {prob * 100:.1f}% probability (popularity < 65)")
        return result
    return None


api_online = check_api_health()
status_html = (
    '<span class="pill-ok">● API: Online</span>'
    if api_online
    else '<span class="pill-local">◆ Mode: Local Artifacts</span>'
)

st.markdown(
    f"""
    <div class="top-bar">
        <div>
            <p class="brand-title">🎵 Spotify ML Pipeline Dashboard</p>
            <p class="brand-sub">Content-based track similarity &amp; popularity prediction (FastAPI + Local Fallback)</p>
        </div>
        <div class="pill-group">
            {status_html}
            <span class="pill-model">Model: HGB + Cosine</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

catalog = load_catalog()
audio_lookup = load_audio_lookup()

tab_sim, tab_pred = st.tabs(["🎵 Similar Tracks", "📈 Predict Popularity"])

if "recs" not in st.session_state:
    st.session_state.recs = []
if "selected_track" not in st.session_state:
    st.session_state.selected_track = catalog[0] if catalog else None
if "pred_result" not in st.session_state:
    st.session_state.pred_result = None

with tab_sim:
    left_col, right_col = st.columns([1.05, 2.15], gap="large")

    with left_col:
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown("### 🔎 Find Similar Tracks")

        if not catalog:
            st.warning("`artifacts/catalog.json` not found. Run `python -m src.pipeline` first.")
            selected_row = None
        else:
            search_q = st.text_input("Search...", placeholder="Track, artist, or genre", key="sim_search")
            filtered = catalog
            if search_q.strip():
                q = search_q.strip().lower()
                filtered = [
                    r
                    for r in catalog
                    if q in str(r.get("track_name", "")).lower()
                    or q in str(r.get("primary_artist", "")).lower()
                    or q in str(r.get("track_genre", "")).lower()
                ]
            if not filtered:
                filtered = catalog[:200]

            label_map = {
                f"{r.get('track_name', 'Unknown')} — {r.get('primary_artist', 'Unknown')} ({r.get('track_genre', 'n/a')})": r
                for r in filtered[:1500]
            }
            selected_label = st.selectbox("Select a track", list(label_map.keys()))
            selected_row = label_map[selected_label]
            top_k = st.slider("Number of recommendations", min_value=1, max_value=20, value=5)

            if st.button("⚡ Get Recommendations", type="primary", use_container_width=True):
                st.session_state.selected_track = selected_row
                try:
                    st.session_state.recs = get_similar_tracks(
                        selected_row["track_id"], top_k=top_k, catalog=catalog, api_online=api_online
                    )
                except Exception as exc:
                    st.error(str(exc))

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown("### 🎛️ Audio Features & Predictor")
        render_predictor(
            prefix="sim",
            api_online=api_online,
            default_genre=selected_row.get("track_genre", "pop") if selected_row else "pop",
            default_artist=selected_row.get("primary_artist", "Unknown") if selected_row else "Unknown",
            button_label="🔮 Predict Popularity",
            cols=2,
            show_inline_result=False,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with right_col:
        sel = st.session_state.selected_track or (catalog[0] if catalog else None)
        recs = st.session_state.recs
        pred = st.session_state.pred_result

        k1, k2, k3 = st.columns(3, gap="medium")
        with k1:
            title = sel.get("track_name", "—") if sel else "—"
            meta = (
                f"{sel.get('primary_artist', 'Unknown')} · {sel.get('track_genre', 'n/a')} | Pop: {sel.get('popularity', 0)}"
                if sel
                else "Run pipeline to load tracks"
            )
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Selected Track</div>'
                f'<div class="kpi-value">{title}</div><div class="kpi-meta">{meta}</div></div>',
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Recommendations Found</div>'
                f'<div class="kpi-value">{len(recs)} similar tracks</div>'
                f'<div class="kpi-meta">generated via Cosine Similarity</div></div>',
                unsafe_allow_html=True,
            )
        with k3:
            if pred:
                prob = float(pred.get("high_popularity_probability", 0.0))
                badge = (
                    '<span class="badge-high">High Popularity</span>'
                    if pred.get("is_high_popularity")
                    else '<span class="badge-std">Standard Tier</span>'
                )
                pred_meta = f"Predicted · {prob * 100:.0f}% Likelihood"
            else:
                badge = '<span class="badge-std">Ready</span>'
                pred_meta = "Click Predict Popularity"
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Model Prediction</div>'
                f'<div>{badge}</div><div class="kpi-meta">{pred_meta}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown("### 📋 Recommended Tracks (Ranked by Similarity)")
        if not recs:
            st.info("Select a track on the left and click **Get Recommendations** to view ranked matches.")
        else:
            st.markdown(
                '<div class="rec-row rec-head">'
                '<div>#</div><div>Track ID</div><div>Track Name</div><div>Genre</div><div>Artist</div><div>Pop</div><div>Similarity</div>'
                "</div>",
                unsafe_allow_html=True,
            )
            for idx, r in enumerate(recs, start=1):
                sim = float(r.get("similarity", 0.0))
                pct = max(0, min(100, int(round(sim * 100))))
                st.markdown(
                    f'<div class="rec-row">'
                    f'<div>#{idx}</div>'
                    f'<div style="color:#94a3b8;font-family:monospace;font-size:0.78rem;">{str(r.get("track_id", ""))[:14]}</div>'
                    f'<div style="font-weight:600;color:#f8fafc;">{r.get("track_name", "")}</div>'
                    f'<div style="color:#cbd5e1;">{r.get("track_genre", "")}</div>'
                    f'<div style="color:#cbd5e1;">{r.get("primary_artist", "")}</div>'
                    f'<div>{r.get("popularity", 0)}</div>'
                    f'<div><div class="bar-track"><div class="bar-fill" style="width:{pct}%;"></div></div>'
                    f'<div style="font-size:0.75rem;color:#86efac;margin-top:3px;">{sim:.2f} ({pct}%)</div></div>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="panel-card">', unsafe_allow_html=True)
        st.markdown("### 📊 Audio Feature Profile Comparison")
        if sel and audio_lookup and sel.get("track_id") in audio_lookup:
            sel_vec = audio_lookup[sel["track_id"]]
            rec_vecs = [audio_lookup[r["track_id"]] for r in recs if r.get("track_id") in audio_lookup]
            if rec_vecs:
                avg_rec = {k: sum(v[k] for v in rec_vecs) / len(rec_vecs) for k in AUDIO_KEYS}
                chart_df = pd.DataFrame(
                    {
                        "Selected Track": [sel_vec[k] for k in AUDIO_KEYS],
                        "Recommended Avg": [avg_rec[k] for k in AUDIO_KEYS],
                    },
                    index=[k.capitalize() for k in AUDIO_KEYS],
                )
                st.bar_chart(chart_df, height=260)
            else:
                st.caption("Fetch recommendations to compare selected track vs. recommended average.")
        else:
            st.caption("Processed audio snapshot not found yet; run `python -m src.pipeline` for live feature bars.")
        st.markdown("</div>", unsafe_allow_html=True)

with tab_pred:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown("### 📊 Model Evaluation Summary")
    if metrics:
        acc = metrics.get("accuracy")
        auc = metrics.get("roc_auc")
        tr = metrics.get("train_rows", "—")
        te = metrics.get("test_rows", "—")
        pos = metrics.get("positive_rate_test")

        m1, m2, m3, m4 = st.columns(4, gap="medium")
        with m1:
            val = f"{acc * 100:.2f}%" if isinstance(acc, (int, float)) else "—"
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Accuracy</div><div class="kpi-value">{val}</div><div class="kpi-meta">Group split (by artist)</div></div>', unsafe_allow_html=True)
        with m2:
            val = f"{auc:.4f}" if isinstance(auc, (int, float)) else "—"
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">ROC-AUC</div><div class="kpi-value">{val}</div><div class="kpi-meta">Ranking quality</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Train / Test Rows</div><div class="kpi-value">{tr} / {te}</div><div class="kpi-meta">Zero artist overlap</div></div>', unsafe_allow_html=True)
        with m4:
            val = f"{pos * 100:.2f}%" if isinstance(pos, (int, float)) else "—"
            st.markdown(f'<div class="kpi-card"><div class="kpi-label">Test Positive Rate</div><div class="kpi-value">{val}</div><div class="kpi-meta">Popularity &ge; 65</div></div>', unsafe_allow_html=True)
    else:
        st.info("No `artifacts/metrics.json` found yet. Run `python -m src.pipeline`.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel-card">', unsafe_allow_html=True)
    st.markdown("### 🎛️ Standalone Popularity Predictor")
    render_predictor(
        prefix="pred",
        api_online=api_online,
        default_genre="pop",
        default_artist="Unknown",
        button_label="🔮 Score Track Popularity",
        cols=3,
        show_inline_result=True,
    )
    if metrics:
        with st.expander("View raw metrics.json"):
            st.json(metrics)
    st.markdown("</div>", unsafe_allow_html=True)