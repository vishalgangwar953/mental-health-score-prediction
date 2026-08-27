"""
MindPulse — Digital Wellbeing Score
------------------------------------
Streamlit front-end for the pipeline trained in your notebook.

It loads the saved pipeline (Mental_Health_Model.pkl) — which already contains every
preprocessing step (imputation, log-transform, scaling, ordinal/one-hot encoding) —
so this file only has to collect raw user input and call .predict() on it.

Run with:
    streamlit run app.py

Note: the theme is set via STREAMLIT_THEME_* environment variables at the top of
this file (before `import streamlit`), so native widgets (sliders, selects,
buttons, alerts) match the custom light styling below — no config.toml needed.
"""

import os

# ---------------------------------------------------------------------------
# Theme — set BEFORE `import streamlit`, since Streamlit reads its config
# (including theme) from these STREAMLIT_* environment variables at import
# time. This does the same job as a .streamlit/config.toml file, just
# without needing a second file — everything lives in this one script.
# ---------------------------------------------------------------------------
os.environ.setdefault("STREAMLIT_THEME_BASE", "light")
os.environ.setdefault("STREAMLIT_THEME_PRIMARY_COLOR", "#6d5ff0")
os.environ.setdefault("STREAMLIT_THEME_BACKGROUND_COLOR", "#f7f8fc")
os.environ.setdefault("STREAMLIT_THEME_SECONDARY_BACKGROUND_COLOR", "#ffffff")
os.environ.setdefault("STREAMLIT_THEME_TEXT_COLOR", "#1c2333")
os.environ.setdefault("STREAMLIT_THEME_FONT", "sans serif")

# Streamlit's own dev toolbar (Deploy, the ⋮ menu, Share/star/GitHub icons)
# kept rendering dark-on-dark no matter which CSS selector targeted it —
# it's not part of .stApp, so page CSS doesn't reliably reach it. This is a
# framework-level setting rather than a CSS override, so it doesn't depend
# on guessing the right selector: it just tells Streamlit not to render that
# toolbar at all. It's dev-only tooling anyway (redeploy, rerun, share) —
# nothing your app's actual users need.
os.environ.setdefault("STREAMLIT_CLIENT_TOOLBAR_MODE", "minimal")

import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ---------------------------------------------------------------------------
# Page config — must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MindPulse — Digital Wellbeing Score",
    page_icon="🧠",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Styling — light theme
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
        :root {
            --mp-bg-1: #f8f9fd;
            --mp-bg-2: #eef1fa;
            --mp-card: #ffffff;
            --mp-card-border: #e4e7f2;
            --mp-text: #1c2333;
            --mp-text-dim: #5b6478;
            --mp-indigo: #5457e5;
            --mp-violet: #8b5cf6;
            --mp-cyan: #06b6d4;
        }

        .stApp {
            background: linear-gradient(180deg, var(--mp-bg-1) 0%, var(--mp-bg-2) 100%);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        /* Default text color for plain Streamlit markdown (headings, paragraphs,
           labels) so it reads dark-on-light instead of the light-on-dark colors
           it inherits from Streamlit's base theme. */
        .stApp, .stApp p, .stApp li, .stApp span, .stMarkdown,
        h1, h2, h3, h4, h5, h6, label {
            color: var(--mp-text);
        }

        /* ---------- Hero ---------- */
        .mp-hero {
            background: linear-gradient(120deg, #5457e5 0%, #8b4cf0 55%, #06b6d4 100%);
            padding: 2.2rem 2.5rem;
            border-radius: 20px;
            margin-bottom: 1.6rem;
            box-shadow: 0 14px 34px rgba(84, 87, 229, 0.22);
        }
        .mp-hero h1 {
            color: #ffffff !important;
            font-size: 2.3rem;
            margin-bottom: 0.3rem;
            letter-spacing: -0.01em;
        }
        .mp-hero p {
            color: rgba(255,255,255,0.95) !important;
            font-size: 1.05rem;
            margin: 0;
        }

        /* ---------- Cards ---------- */
        .mp-card {
            background: var(--mp-card);
            border: 1px solid var(--mp-card-border);
            border-radius: 16px;
            padding: 1.5rem 1.7rem;
            box-shadow: 0 6px 18px rgba(31, 41, 68, 0.06);
            display: flex;
            flex-direction: column;
            height: 100%;
        }
        .mp-card h3 {
            margin-top: 0;
            margin-bottom: 0.8rem;
            color: var(--mp-text);
            font-size: 1.05rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .mp-card ul {
            margin: 0;
            padding-left: 1.1rem;
        }
        .mp-card li {
            color: var(--mp-text-dim);
            font-size: 0.87rem;
            line-height: 1.65;
            margin-bottom: 0.3rem;
        }
        .mp-card p {
            color: var(--mp-text-dim);
            font-size: 0.87rem;
            line-height: 1.65;
            margin: 0;
        }

        /* ---------- Equal-height card rows ---------- */
        .mp-grid-2x2 {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1.1rem;
            margin-bottom: 1.1rem;
            align-items: stretch;
        }
        @media (max-width: 900px) {
            .mp-grid-2x2 { grid-template-columns: 1fr; }
        }

        .mp-grid-3 {
            display: grid;
            grid-template-columns: 1fr 1fr 1fr;
            gap: 1.1rem;
            align-items: stretch;
        }
        @media (max-width: 900px) {
            .mp-grid-3 { grid-template-columns: 1fr; }
        }

        /* ---------- Score box (stays colored + white text, even on light bg) ---------- */
        .mp-score-box {
            border-radius: 20px;
            padding: 2rem;
            text-align: center;
            color: #ffffff;
            box-shadow: 0 16px 32px rgba(0,0,0,0.14);
        }
        .mp-score-box, .mp-score-box * {
            color: #ffffff !important;
        }
        .mp-score-num {
            font-size: 3.6rem;
            font-weight: 800;
            line-height: 1;
        }
        .mp-score-label {
            font-size: 1.1rem;
            opacity: 0.95;
            margin-top: 0.4rem;
        }

        .mp-tip {
            background: #f5f3ff;
            border: 1px solid #e6defc;
            border-left: 4px solid var(--mp-violet);
            padding: 0.9rem 1.1rem;
            border-radius: 10px;
            margin-bottom: 0.6rem;
            color: #3f3d56;
            font-size: 0.92rem;
            line-height: 1.55;
        }

        .mp-disclaimer {
            background: #fff8e8;
            border: 1px solid #ffe9b8;
            border-left: 4px solid #f5a623;
            padding: 1rem 1.2rem;
            border-radius: 10px;
            color: #8a5d0a;
            font-size: 0.88rem;
            line-height: 1.55;
            margin-top: 1.5rem;
        }

        div[data-testid="stForm"] {
            background: #ffffff;
            border: 1px solid var(--mp-card-border);
            border-radius: 18px;
            padding: 1.6rem 1.8rem;
            box-shadow: 0 6px 18px rgba(31, 41, 68, 0.05);
        }

        /* Regular buttons AND the form-submit button (Streamlit renders the
           submit button as a distinct component with its own default dark
           styling, so it needs to be targeted explicitly or it stays black
           with invisible text until hovered). */
        .stButton > button,
        .stFormSubmitButton > button,
        div[data-testid="stFormSubmitButton"] button,
        button[kind="formSubmit"],
        button[kind="primaryFormSubmit"],
        button[kind="secondaryFormSubmit"] {
            background: linear-gradient(120deg, var(--mp-indigo), var(--mp-violet)) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.6rem 1.4rem !important;
            font-weight: 600 !important;
            width: 100%;
            box-shadow: 0 8px 20px rgba(84, 87, 229, 0.25) !important;
        }
        .stButton > button:hover,
        .stFormSubmitButton > button:hover,
        div[data-testid="stFormSubmitButton"] button:hover,
        button[kind="formSubmit"]:hover,
        button[kind="primaryFormSubmit"]:hover,
        button[kind="secondaryFormSubmit"]:hover {
            opacity: 0.92 !important;
        }
        .stButton > button p,
        .stButton > button div,
        .stFormSubmitButton > button p,
        .stFormSubmitButton > button div,
        div[data-testid="stFormSubmitButton"] button p,
        div[data-testid="stFormSubmitButton"] button div,
        button[kind="formSubmit"] p,
        button[kind="primaryFormSubmit"] p,
        button[kind="secondaryFormSubmit"] p {
            color: #ffffff !important;
        }

        /* ---------- Top-level nav tabs (and form sub-tabs) ---------- */
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
            background: #eef1fa;
            padding: 8px;
            border-radius: 14px;
            border: 1px solid var(--mp-card-border);
            margin-bottom: 0.6rem;
        }
        .stTabs button[data-baseweb="tab"] {
            height: 44px;
            padding: 0 18px !important;
            border-radius: 10px;
            color: var(--mp-text-dim);
            font-weight: 600;
            font-size: 0.92rem;
            background: transparent;
        }
        .stTabs button[data-baseweb="tab"] p {
            color: inherit;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(120deg, var(--mp-indigo), var(--mp-violet)) !important;
        }
        .stTabs [aria-selected="true"] p {
            color: #ffffff !important;
        }
        /* Kill Streamlit's default underline indicator — the pill background
           already shows which tab is active, so no underline is needed. */
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"] {
            background: transparent !important;
            box-shadow: none !important;
        }

        /* ---------- Top-level nav, as a session_state-backed radio styled
           to look like the same pill tabs (see the comment above the
           st.radio call for why it's not st.tabs anymore). ---------- */
        div[data-testid="stRadio"] > div[role="radiogroup"] {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            background: #eef1fa;
            padding: 8px;
            border-radius: 14px;
            border: 1px solid var(--mp-card-border);
        }
        div[data-testid="stRadio"] label {
            background: transparent;
            border-radius: 10px;
            padding: 0.55rem 1.1rem !important;
            margin: 0 !important;
            cursor: pointer;
        }
        div[data-testid="stRadio"] label div[data-testid="stMarkdownContainer"] p {
            color: var(--mp-text-dim);
            font-weight: 600;
            font-size: 0.92rem;
            margin: 0;
        }
        /* hide the native radio dot — the pill background is the indicator */
        div[data-testid="stRadio"] label > div:first-child {
            display: none;
        }
        div[data-testid="stRadio"] label:has(input:checked) {
            background: linear-gradient(120deg, var(--mp-indigo), var(--mp-violet));
        }
        div[data-testid="stRadio"] label:has(input:checked) div[data-testid="stMarkdownContainer"] p {
            color: #ffffff !important;
        }

        /* ---------- Model comparison bars ---------- */
        .mp-metric-row {
            margin-bottom: 1.15rem;
        }
        .mp-metric-row:last-child {
            margin-bottom: 0;
        }
        .mp-metric-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            font-size: 0.86rem;
            color: var(--mp-text-dim);
            margin-bottom: 0.45rem;
        }
        .mp-metric-top span {
            flex: 1 1 auto;
        }
        .mp-metric-top b {
            flex: 0 0 auto;
            color: var(--mp-text);
            background: #eef1fa;
            border: 1px solid #dde2f2;
            border-radius: 999px;
            padding: 0.15rem 0.6rem;
            font-size: 0.82rem;
        }
        .mp-metric-bar-track {
            background: #eef1fa;
            border-radius: 999px;
            height: 8px;
            overflow: hidden;
        }
        .mp-metric-bar-fill {
            height: 100%;
            border-radius: 999px;
        }

        .mp-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .mp-pill {
            background: #eef1fa;
            border: 1px solid #dde2f2;
            color: #4b5468;
            font-size: 0.78rem;
            padding: 0.32rem 0.75rem;
            border-radius: 999px;
        }

        /* ---------- Best-effort light styling for native widgets ---------- */
        [data-baseweb="select"] > div {
            background: #ffffff !important;
            border-color: var(--mp-card-border) !important;
        }
        /* The selected value shown in the CLOSED box wasn't just a <span> —
           it's nested divs, so the earlier span-only rule missed it and it
           stayed near-invisible light gray. Cover every text node inside. */
        [data-baseweb="select"] div,
        [data-baseweb="select"] span,
        [data-testid="stSelectbox"] div[data-baseweb="select"] * {
            color: var(--mp-text) !important;
        }
        /* The dropdown OPTIONS LIST renders in a floating popover, separate
           from the closed select box above — it was still using dark-theme
           colors (white text on white background = invisible options). */
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        ul[role="listbox"] {
            background: #ffffff !important;
        }
        [data-baseweb="menu"] li,
        ul[role="listbox"] li,
        [role="option"] {
            background: #ffffff !important;
            color: var(--mp-text) !important;
        }
        [role="option"]:hover,
        [aria-selected="true"][role="option"] {
            background: #eef1fa !important;
            color: var(--mp-text) !important;
        }

        [data-testid="stNotificationContentInfo"] {
            background: #eef4ff !important;
            color: #1c2333 !important;
            border-radius: 10px;
        }
        [data-testid="stNotificationContentError"] {
            background: #fdeeee !important;
            color: #7a1f1f !important;
            border-radius: 10px;
        }

        /* Inline `code` badges (e.g. Study_Hours, Stress_Level in "Under the
           hood") were still using the dark terminal-style black/green — swap
           for a light pill that matches the rest of the card system. */
        .mp-card code {
            background: #eef1fa;
            color: #5457e5;
            border: 1px solid #dde2f2;
            padding: 0.15rem 0.45rem;
            border-radius: 6px;
            font-size: 0.82rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load the trained pipeline
# ---------------------------------------------------------------------------
MODEL_PATH = Path("Mental_Health_Model.pkl")


@st.cache_resource
def load_pipeline(path: Path):
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Hero header (always visible, above the tabs)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="mp-hero">
        <h1>🧠 MindPulse</h1>
        <p>Predicting a student's <b>Mental Health Score</b> from social media habits, sleep,
        study time, activity, and stress — trained on 5,000 student records.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(
        f"Couldn't find **{MODEL_PATH.name}** in this folder. Run the last cell of "
        "your notebook first (it saves this file with `joblib.dump(...)`), then place "
        "it next to `app.py` and refresh."
    )
    st.stop()

pipeline = load_pipeline(MODEL_PATH)

# ---------------------------------------------------------------------------
# Top-level navigation — replaces the sidebar
#
# NOTE: this used to be st.tabs(). Streamlit's tabs have a known quirk when a
# form lives inside one of them: the very first rerun triggered by a form
# submit can silently reset which tab is "active" back to the first one
# (a frontend/backend state-sync timing issue), even though every submit
# after that behaves correctly. A radio button backed by st.session_state
# doesn't have that failure mode — its value always persists exactly as set,
# on the first rerun and every one after — so it's used here instead and
# styled with CSS to look like the same pill-tab nav.
# ---------------------------------------------------------------------------
NAV_OPTIONS = ["🏠  Overview", "⚙️  How It Works", "🔮  Predict My Score"]
if "mp_active_nav" not in st.session_state:
    st.session_state.mp_active_nav = NAV_OPTIONS[0]

active_nav = st.radio(
    "Navigate",
    NAV_OPTIONS,
    horizontal=True,
    label_visibility="collapsed",
    key="mp_active_nav",
)

# ===========================================================================
# SECTION 1 — Overview
# ===========================================================================
if active_nav == NAV_OPTIONS[0]:
    st.markdown("## Welcome to MindPulse")
    st.markdown(
        "A regression project that predicts a **Mental_Health_Score** (roughly 3–10) "
        "from a student's digital habits and lifestyle — a **wellbeing score**, not a "
        "clinical diagnosis. Use the tabs above to explore how it works, or jump "
        "straight to **Predict My Score** to try it yourself."
    )

    # All three cards share one grid so they're guaranteed the same size —
    # no more "box 1 looks different" drift from background position.
    st.markdown(
        """
        <div class="mp-grid-3">
            <div class="mp-card">
                <h3>📱 What it looks at</h3>
                <p>
                    Screen time, phone unlocks, most-used platform, and why you use it,
                    alongside study hours, sleep, physical activity, and stress level.
                </p>
            </div>
            <div class="mp-card">
                <h3>🧮 How it predicts</h3>
                <p>
                    A trained scikit-learn pipeline handles all the preprocessing
                    internally and outputs a single score from 0–10 based on patterns
                    learned from 5,000 student records.
                </p>
            </div>
            <div class="mp-card">
                <h3>🎯 What you get back</h3>
                <p>
                    Your predicted score, a plain-language wellbeing label (Thriving →
                    Struggling), and a few tips on what's likely pulling the score up
                    or down.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="mp-disclaimer">
        ⚠️ <b>This is a data-driven estimate from a student survey dataset — not a diagnosis.</b>
        It's meant for learning and self-reflection, not clinical assessment.
        </div>
        """,
        unsafe_allow_html=True,
    )

# ===========================================================================
# SECTION 2 — How It Works (content that used to live in the sidebar)
# ===========================================================================
elif active_nav == NAV_OPTIONS[1]:
    st.markdown("## How MindPulse works")

    # All four cards live in one 2x2 grid so each row's height is driven by
    # its tallest card — "Under the hood" always lines up with "Model
    # comparison", and "What tends to matter most" always lines up with
    # "Built with".
    st.markdown(
        """
        <div class="mp-grid-2x2">
            <div class="mp-card">
                <h3>⚙️ Under the hood</h3>
                <ul>
                    <li>Duplicates dropped, impossible negative activity hours clipped</li>
                    <li>Skewed <code>Study_Hours</code> log-transformed, other numeric features scaled</li>
                    <li><code>Stress_Level</code> ordinally encoded (Low → Very High)</li>
                    <li>Nominal features (platform, purpose, country, etc.) one-hot encoded</li>
                    <li>Preprocessing + model saved together as one pipeline</li>
                </ul>
            </div>
            <div class="mp-card">
                <h3>📊 Model comparison (test R²)</h3>
                <div class="mp-metric-row">
                    <div class="mp-metric-top"><span>Linear Regression</span><b>0.74</b></div>
                    <div class="mp-metric-bar-track">
                        <div class="mp-metric-bar-fill" style="width:74%; background:#a3a9c2;"></div>
                    </div>
                </div>
                <div class="mp-metric-row">
                    <div class="mp-metric-top"><span>Random Forest (tuned)</span><b>0.88</b></div>
                    <div class="mp-metric-bar-track">
                        <div class="mp-metric-bar-fill" style="width:88%; background:linear-gradient(90deg, var(--mp-violet), var(--mp-cyan));"></div>
                    </div>
                </div>
                <div class="mp-metric-row">
                    <div class="mp-metric-top"><span>Random Forest (default) ✓</span><b>0.89</b></div>
                    <div class="mp-metric-bar-track">
                        <div class="mp-metric-bar-fill" style="width:89%; background:linear-gradient(90deg, var(--mp-indigo), var(--mp-violet));"></div>
                    </div>
                </div>
            </div>
            <div class="mp-card">
                <h3>🔎 What tends to matter most</h3>
                <p>
                    EDA pointed to <b>stress level</b>, <b>sleep hours</b>, and
                    <b>daily social media usage</b> as the features that move the
                    predicted score the most.
                </p>
            </div>
            <div class="mp-card">
                <h3>🛠️ Built with</h3>
                <div class="mp-pill-row">
                    <span class="mp-pill">Streamlit</span>
                    <span class="mp-pill">scikit-learn</span>
                    <span class="mp-pill">pandas</span>
                    <span class="mp-pill">joblib</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("Educational / portfolio project — not a medical tool.")

# ===========================================================================
# SECTION 3 — Predict My Score
# ===========================================================================
else:
    st.markdown("## 📝 Tell us about yourself")

    with st.form("mindpulse_form"):
        form_tab1, form_tab2, form_tab3 = st.tabs(
            ["👤 Demographics", "📱 Digital Habits", "🌙 Lifestyle & Stress"]
        )

        with form_tab1:
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.slider("Age", min_value=13, max_value=60, value=21)
            with c2:
                gender = st.selectbox("Gender", ["Female", "Male", "Other / Prefer not to say"])
            with c3:
                academic_level = st.selectbox(
                    "Academic Level", ["High School", "Undergraduate", "Graduate"]
                )

            country = st.selectbox(
                "Country",
                ["India", "USA", "Canada", "Australia", "UK", "Germany", "Mexico",
                 "Turkey", "France", "Other"],
                help="Pick the closest match — anything outside this list is grouped as 'Other', "
                     "same as how the model was trained.",
            )

        with form_tab2:
            c1, c2 = st.columns(2)
            with c1:
                avg_daily_usage = st.slider(
                    "Average Daily Social Media Usage (hours)", 0.0, 16.0, 5.0, 0.1
                )
                most_used_platform = st.selectbox(
                    "Most Used Platform",
                    ["Instagram", "TikTok", "YouTube", "WhatsApp", "Facebook", "Snapchat",
                     "Twitter", "LinkedIn", "WeChat", "LINE", "KakaoTalk", "VKontakte"],
                )
            with c2:
                daily_unlocks = st.slider("Daily Phone Unlocks", 0, 500, 170, 1)
                purpose_of_use = st.selectbox(
                    "Main Purpose of Use",
                    ["Entertainment", "Networking", "Education"],
                )

        with form_tab3:
            c1, c2, c3 = st.columns(3)
            with c1:
                study_hours = st.slider("Study Hours / day", 0.0, 16.0, 3.0, 0.1)
            with c2:
                sleep_hours = st.slider("Sleep Hours / night", 0.0, 14.0, 6.6, 0.1)
            with c3:
                physical_activity = st.slider("Physical Activity (hours/day)", 0.0, 10.0, 1.8, 0.1)

            stress_level = st.select_slider(
                "Current Stress Level",
                options=["Low", "Medium", "High", "Very High"],
                value="Medium",
            )

        submitted = st.form_submit_button("🔮 Predict My Score")

    # -----------------------------------------------------------------
    # Prediction + result
    # -----------------------------------------------------------------
    if submitted:
        gender_value = gender if gender in ("Male", "Female") else "Other"

        input_df = pd.DataFrame(
            [{
                "Study_Hours": study_hours,
                "Age": age,
                "Avg_Daily_Usage_Hours": avg_daily_usage,
                "Daily_Unlocks": daily_unlocks,
                "Physical_Activity_Hours": physical_activity,
                "Sleep_Hours_Per_Night": sleep_hours,
                "Stress_Level": stress_level,
                "Gender": gender_value,
                "Academic_Level": academic_level,
                "Most_Used_Platform": most_used_platform,
                "Purpose_Of_Use": purpose_of_use,
                "Grouped_country": country,
            }]
        )

        try:
            prediction = float(pipeline.predict(input_df)[0])
        except Exception as e:
            st.error(f"Something went wrong while predicting: {e}")
            st.stop()

        prediction_clamped = max(0.0, min(10.0, prediction))

        if prediction_clamped >= 7.5:
            color1, color2, label, emoji = "#0e9f6e", "#22d3a5", "Thriving", "🌿"
        elif prediction_clamped >= 6.0:
            color1, color2, label, emoji = "#0e8fae", "#29d3e0", "Doing Well", "🙂"
        elif prediction_clamped >= 4.5:
            color1, color2, label, emoji = "#c8790e", "#f5a623", "Could Use Support", "😐"
        else:
            color1, color2, label, emoji = "#c23636", "#ef5a5a", "Struggling", "😟"

        st.markdown("## 🎯 Result")
        left, right = st.columns([1, 1.6])

        with left:
            st.markdown(
                f"""
                <div class="mp-score-box" style="background: linear-gradient(135deg, {color1}, {color2});">
                    <div class="mp-score-num">{prediction_clamped:.1f}</div>
                    <div class="mp-score-label">out of 10</div>
                    <div class="mp-score-label" style="margin-top:0.8rem; font-size:1.3rem;">
                        {emoji} {label}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(prediction_clamped / 10)

        with right:
            st.markdown(
                '<div class="mp-card" style="margin-bottom: 1rem;"><h3>💡 What this score reflects</h3></div>',
                unsafe_allow_html=True,
            )

            tips = []
            if stress_level in ("High", "Very High"):
                tips.append("Your reported **stress level** is one of the strongest drivers of this score — "
                            "small, consistent stress-management habits tend to move it the most.")
            if sleep_hours < 6.5:
                tips.append("**Sleep** came in under the dataset's average (~6.6 hrs) — sleep is one of the "
                            "top features the model relies on.")
            if avg_daily_usage > 6:
                tips.append("**Daily usage** is on the higher side of the range seen in training data — "
                            "usage patterns strongly influenced this prediction.")
            if physical_activity < 1.0:
                tips.append("**Physical activity** is relatively low compared to the typical student in this dataset.")
            if not tips:
                tips.append("Your inputs are close to the dataset average across the board — nothing stands out "
                            "as a strong pull in either direction.")

            for t in tips:
                st.markdown(f'<div class="mp-tip">{t}</div>', unsafe_allow_html=True)

        st.markdown(
            """
            <div class="mp-disclaimer">
            ⚠️ <b>This is a data-driven estimate from a student survey dataset — not a diagnosis.</b>
            It's meant for learning and self-reflection, not clinical assessment. If you're genuinely
            struggling, please talk to a counselor, doctor, or a trusted person in your life — a model
            trained on 5,000 rows of survey data can't know your actual situation the way a real
            conversation can.
            </div>
            """,
            unsafe_allow_html=True,
        )

    else:
        st.info("Fill in the form above and click **Predict My Score** to see your result.")