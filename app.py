import streamlit as st
import joblib
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MindPulse — Wellbeing Risk Checker",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Load model assets ─────────────────────────────────────────────────────────
@st.cache_resource
def load_assets():
    model    = joblib.load("lr_model.pkl")
    scaler   = joblib.load("scaler.pkl")
    with open("feature_cols.json") as f:
        features = json.load(f)
    return model, scaler, features

model, scaler, feature_cols = load_assets()

# ── Global styles ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Playfair+Display:wght@700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 4rem; max-width: 1100px; }

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #8B0000 0%, #5a0000 100%);
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    color: white;
}
.hero h1 {
    font-family: 'Playfair Display', serif;
    font-size: 2.6rem;
    margin: 0 0 0.5rem;
    color: #FFD700;
    line-height: 1.2;
}
.hero p {
    font-size: 1rem;
    color: rgba(255,255,255,0.85);
    margin: 0;
    max-width: 600px;
    line-height: 1.7;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,215,0,0.15);
    border: 1px solid #FFD700;
    color: #FFD700;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 1rem;
    text-transform: uppercase;
}

/* Section headers */
.section-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #8B0000;
    margin: 2rem 0 1rem;
    padding-bottom: 6px;
    border-bottom: 2px solid #8B0000;
}

/* Result card */
.result-card {
    border-radius: 14px;
    padding: 2rem 2.2rem;
    margin-top: 1rem;
    border: 1.5px solid;
}
.result-low  { background:#f0faf4; border-color:#2ecc71; }
.result-mod  { background:#fffbf0; border-color:#f39c12; }
.result-high { background:#fff5f5; border-color:#8B0000; }

.result-label {
    font-family: 'Playfair Display', serif;
    font-size: 2rem;
    font-weight: 700;
    margin: 0 0 0.4rem;
}
.label-low  { color: #1a7a3a; }
.label-mod  { color: #a06000; }
.label-high { color: #8B0000; }

.result-tip {
    font-size: 0.92rem;
    color: #555;
    line-height: 1.7;
    margin-top: 0.75rem;
}

/* Metric pills */
.metric-row { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 1rem; }
.metric-pill {
    background: white;
    border: 0.5px solid #ddd;
    border-radius: 999px;
    padding: 4px 14px;
    font-size: 0.82rem;
    color: #444;
}

/* Slider label override */
div[data-testid="stSlider"] label {
    font-size: 0.88rem !important;
    color: #333 !important;
}

/* Input label */
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    font-size: 0.88rem !important;
    color: #333 !important;
}

/* Predict button */
div[data-testid="stButton"] > button {
    background: #8B0000 !important;
    color: #FFD700 !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.75rem 2.5rem !important;
    width: 100% !important;
    transition: opacity 0.2s !important;
}
div[data-testid="stButton"] > button:hover {
    opacity: 0.88 !important;
}

/* Divider */
hr { border: none; border-top: 0.5px solid #e5e5e5; margin: 1.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ── Hero ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-badge">Supervised ML · Logistic Regression · 95.88% Accuracy</div>
    <h1>MindPulse</h1>
    <p>Answer a few questions about your social media habits and mental health.
    Our trained model will assess your wellbeing risk level and explain what's driving it.</p>
</div>
""", unsafe_allow_html=True)

# ── Form ──────────────────────────────────────────────────────────────────────
with st.form("prediction_form"):

    # ── Demographics ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Demographics</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=10, max_value=80, value=22)
    with col2:
        gender = st.selectbox("Gender", ["Female", "Male", "Non-binary / Other"])
        gender_enc = {"Female": 0, "Male": 1, "Non-binary / Other": 2}[gender]
    with col3:
        relationship = st.selectbox("Relationship status",
            ["Divorced", "In a relationship", "Married", "Single"])
        rel_enc = {"Divorced": 0, "In a relationship": 1, "Married": 2, "Single": 3}[relationship]

    col4, col5, col6 = st.columns(3)
    with col4:
        occupation = st.selectbox("Occupation",
            ["School student", "Salaried worker", "Self-employed", "University student"])
        occ_enc = {"School student": 0, "Salaried worker": 1,
                   "Self-employed": 2, "University student": 3}[occupation]
    with col5:
        org_type = st.selectbox("Organisation type",
            ["Company", "Government", "University", "Unknown / Other"])
        org_enc = {"Company": 0, "Government": 1, "University": 2, "Unknown / Other": 3}[org_type]
    with col6:
        platform_count = st.number_input("Number of platforms used", min_value=1, max_value=10, value=3)

    # ── Usage ─────────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Social Media Usage</div>', unsafe_allow_html=True)
    col7, col8 = st.columns([2, 1])
    with col7:
        usage_label = st.selectbox("Average daily time on social media",
            ["Less than 1 hour", "1–2 hours", "2–3 hours",
             "3–4 hours", "4–5 hours", "More than 5 hours"])
        usage_enc = {"Less than 1 hour": 1, "1–2 hours": 2, "2–3 hours": 3,
                     "3–4 hours": 4, "4–5 hours": 5, "More than 5 hours": 6}[usage_label]

    # ── SM Behaviour ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Social Media Behaviour &nbsp;·&nbsp; 1 = never &nbsp;·&nbsp; 5 = always</div>',
                unsafe_allow_html=True)
    col9, col10, col11 = st.columns(3)
    with col9:
        purposeless  = st.slider("Using SM without a clear purpose", 1, 5, 3)
    with col10:
        distracted   = st.slider("Distracted by SM when busy", 1, 5, 3)
    with col11:
        restless     = st.slider("Restless / anxious without SM", 1, 5, 2)

    # ── Mental Health ─────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Mental Health Indicators &nbsp;·&nbsp; 1 = not at all &nbsp;·&nbsp; 5 = very much</div>',
                unsafe_allow_html=True)

    col12, col13, col14 = st.columns(3)
    with col12:
        easily_dist  = st.slider("How easily distracted are you?", 1, 5, 3)
        worries      = st.slider("Bothered by worries", 1, 5, 2)
        concentration= st.slider("Difficulty concentrating", 1, 5, 2)
    with col13:
        comparison   = st.slider("Comparing yourself to others on SM", 1, 5, 3)
        validation   = st.slider("Seeking likes / validation on SM", 1, 5, 2)
        depressed    = st.slider("Feeling depressed or down", 1, 5, 2)
    with col14:
        interest     = st.slider("Fluctuating interest in daily activities", 1, 5, 2)
        sleep        = st.slider("Issues regarding sleep", 1, 5, 2)

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("Predict My Wellbeing Risk")

# ── Prediction ────────────────────────────────────────────────────────────────
if submitted:
    input_data = pd.DataFrame([{
        'age':                  age,
        'gender':               gender_enc,
        'relationship_status':  rel_enc,
        'occupation':           occ_enc,
        'org_type':             org_enc,
        'daily_usage_time':     usage_enc,
        'purposeless_usage':    purposeless,
        'distracted_by_sm':     distracted,
        'restless_without_sm':  restless,
        'easily_distracted':    easily_dist,
        'bothered_by_worries':  worries,
        'concentration_issues': concentration,
        'comparison_to_others': comparison,
        'validation_seeking':   validation,
        'feel_depressed':       depressed,
        'interest_fluctuation': interest,
        'sleep_issues':         sleep,
        'platform_count':       platform_count,
    }])

    # Align columns to training order
    input_data = input_data[feature_cols]
    input_scaled = scaler.transform(input_data)

    prediction    = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]

    risk_meta = {
        0: {
            "label": "Low Risk",
            "emoji": "🟢",
            "card":  "result-low",
            "text":  "label-low",
            "tip":   ("Your social media habits appear healthy. Keep maintaining "
                      "clear boundaries around screen time and stay mindful of how "
                      "platforms affect your mood and sleep."),
            "color": "#2ecc71"
        },
        1: {
            "label": "Moderate Risk",
            "emoji": "🟡",
            "card":  "result-mod",
            "text":  "label-mod",
            "tip":   ("You show some signs of social media-related stress. "
                      "Consider setting daily screen time limits, scheduling "
                      "phone-free hours, and checking in on your sleep quality."),
            "color": "#f39c12"
        },
        2: {
            "label": "High Risk",
            "emoji": "🔴",
            "card":  "result-high",
            "text":  "label-high",
            "tip":   ("Your responses suggest social media is significantly affecting "
                      "your mental wellbeing. A structured digital detox and speaking "
                      "with a counsellor or trusted person could make a real difference."),
            "color": "#8B0000"
        }
    }

    meta = risk_meta[prediction]
    conf = probabilities[prediction] * 100

    # ── Result card ───────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="result-card {meta['card']}">
        <div style="font-size:0.8rem; font-weight:600; letter-spacing:0.1em;
                    text-transform:uppercase; color:#888; margin-bottom:0.4rem;">
            Your result
        </div>
        <div class="result-label {meta['text']}">{meta['emoji']} {meta['label']}</div>
        <div class="metric-row">
            <div class="metric-pill">Model confidence: <b>{conf:.1f}%</b></div>
            <div class="metric-pill">Daily usage: <b>{usage_label}</b></div>
            <div class="metric-pill">Platforms used: <b>{platform_count}</b></div>
        </div>
        <div class="result-tip">{meta['tip']}</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

   
    # ── Footer note ───────────────────────────────────────────────────────────
    st.markdown("""
    <hr>
    <p style="font-size:0.78rem; color:#aaa; text-align:center; line-height:1.8;">
    MindPulse is a portfolio ML project built on survey data. It is not a clinical tool
    and should not replace professional mental health advice.<br>
    Model: Logistic Regression &nbsp;·&nbsp; Accuracy: 95.88% &nbsp;·&nbsp;
    Dataset: Social Media & Mental Health (Kaggle)
    </p>
    """, unsafe_allow_html=True)
