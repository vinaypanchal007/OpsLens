from pathlib import Path

import joblib
import streamlit as st


st.set_page_config(
    page_title="OpsLens | IT Ticket Router",
    page_icon="O",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "opslens_ticket_classifier.joblib"
ARTIFACT_MODEL_PATH = ROOT_DIR / "artifacts" / "opslens_ticket_classifier.joblib"

TEAMS = {
    "application": "Application Support",
    "network": "Network Support",
    "database": "Database Support",
    "access": "Access Support",
}

EXAMPLES = {
    "VPN drops": "My VPN connection drops every time I join a video call.",
    "Sign-in blocked": "My password reset link expired and I cannot sign in.",
    "Portal freezes": "The web app freezes when I submit a form.",
    "Query blocked": "The database query is waiting for a locked table.",
}


@st.cache_resource
def load_model(path: str, modified_ns: int):
    artifact = joblib.load(path)
    return artifact["pipeline"] if isinstance(artifact, dict) else artifact


def clear_prediction():
    st.session_state.pop("category", None)


def use_example(text: str):
    st.session_state.ticket = text
    clear_prediction()


def resolve_model_path() -> Path | None:
    if MODEL_PATH.is_file():
        return MODEL_PATH
    if ARTIFACT_MODEL_PATH.is_file():
        return ARTIFACT_MODEL_PATH
    return None


st.html(
    """
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

  :root {
    --ink: #14213d;
    --muted: #67758e;
    --line: #dfe6ef;
    --brand: #146ef5;
    --brand-dark: #0d56c7;
    --surface: #ffffff;
    --canvas: #f5f7fb;
  }

  .stApp {
    background:
      radial-gradient(circle at 85% 5%, rgba(20, 110, 245, 0.09), transparent 26rem),
      var(--canvas);
    color: var(--ink);
  }

  [data-testid="stHeader"] {
    background: transparent;
  }

  .block-container {
    max-width: 1120px;
    padding-top: 3.25rem;
    padding-bottom: 4rem;
  }

  .ops-nav {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    margin-bottom: 2.5rem;
    color: var(--ink);
    font-family: "Manrope", sans-serif;
    font-size: 0.78rem;
    font-weight: 800;
    letter-spacing: 0.16em;
    text-transform: uppercase;
  }

  .ops-logo {
    display: grid;
    width: 34px;
    height: 34px;
    place-items: center;
    border-radius: 10px;
    background: var(--brand);
    color: white;
    font-size: 1rem;
    letter-spacing: 0;
    box-shadow: 0 8px 18px rgba(20, 110, 245, 0.24);
  }

  .ops-hero {
    max-width: 760px;
    margin-bottom: 2.25rem;
  }

  .ops-eyebrow {
    margin: 0 0 0.85rem;
    color: var(--brand);
    font-family: "DM Sans", sans-serif;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
  }

  .ops-hero h1 {
    margin: 0;
    color: var(--ink);
    font-family: "Manrope", sans-serif;
    font-size: clamp(2.2rem, 5vw, 4.25rem);
    font-weight: 800;
    letter-spacing: -0.045em;
    line-height: 1.04;
  }

  .ops-hero p {
    max-width: 670px;
    margin: 1.1rem 0 0;
    color: var(--muted);
    font-family: "DM Sans", sans-serif;
    font-size: 1.05rem;
    line-height: 1.7;
  }

  .ops-card {
    padding: 2rem;
    border: 1px solid rgba(223, 230, 239, 0.9);
    border-radius: 20px;
    background: rgba(255, 255, 255, 0.92);
    box-shadow: 0 18px 55px rgba(21, 35, 61, 0.08);
  }

  .ops-card-title {
    margin: 0 0 0.35rem;
    color: var(--ink);
    font-family: "Manrope", sans-serif;
    font-size: 1.15rem;
    font-weight: 700;
  }

  .ops-card-copy {
    margin: 0 0 1.25rem;
    color: var(--muted);
    font-family: "DM Sans", sans-serif;
    font-size: 0.94rem;
  }

  .stButton > button {
    min-height: 42px;
    border: 1px solid var(--line);
    border-radius: 11px;
    background: #f8fafc;
    color: #455570;
    font-family: "DM Sans", sans-serif;
    font-weight: 600;
    transition: all 180ms ease;
  }

  .stButton > button:hover {
    border-color: #bed3fa;
    background: #eef5ff;
    color: var(--brand-dark);
  }

  .stButton > button[kind="primary"] {
    width: 100%;
    min-height: 50px;
    border: 0;
    background: var(--brand);
    color: white;
    font-weight: 700;
    box-shadow: 0 10px 22px rgba(20, 110, 245, 0.22);
  }

  .stButton > button[kind="primary"]:hover {
    background: var(--brand-dark);
    color: white;
  }

  div[data-testid="stTextArea"] textarea {
    border: 1px solid var(--line);
    border-radius: 13px;
    background: #fbfcfe;
    color: var(--ink);
    font-family: "DM Sans", sans-serif;
  }

  div[data-testid="stTextArea"] textarea:focus {
    border-color: var(--brand);
    box-shadow: 0 0 0 3px rgba(20, 110, 245, 0.12);
  }

  div[data-testid="stTextArea"] label,
  div[data-testid="stTextInput"] label {
    color: var(--ink);
    font-family: "DM Sans", sans-serif;
    font-weight: 600;
  }

  .result-panel {
    min-height: 265px;
    padding: 2rem;
    border: 1px solid rgba(223, 230, 239, 0.9);
    border-radius: 20px;
    background: linear-gradient(145deg, #edf5ff 0%, #ffffff 70%);
  }

  .result-icon {
    display: grid;
    width: 48px;
    height: 48px;
    margin-bottom: 1.25rem;
    place-items: center;
    border-radius: 14px;
    background: #dceaff;
    color: var(--brand);
    font-size: 1.35rem;
  }

  .result-panel h2 {
    margin: 0 0 0.55rem;
    color: var(--ink);
    font-family: "Manrope", sans-serif;
    font-size: 1.35rem;
  }

  .result-panel p {
    margin: 0;
    color: var(--muted);
    font-family: "DM Sans", sans-serif;
    line-height: 1.65;
  }

  .result-team {
    display: inline-block;
    margin-top: 1.2rem;
    padding: 0.7rem 1rem;
    border-radius: 10px;
    background: var(--brand);
    color: white;
    font-family: "DM Sans", sans-serif;
    font-weight: 700;
  }

  .result-note {
    display: block;
    margin-top: 1.1rem;
    color: #7a879d;
    font-size: 0.82rem;
  }

  .stAlert {
    border-radius: 12px;
  }

  @media (max-width: 700px) {
    .block-container {
      padding-top: 2rem;
    }
    .ops-nav {
      margin-bottom: 2rem;
    }
    .ops-card,
    .result-panel {
      padding: 1.35rem;
      border-radius: 16px;
    }
  }
</style>
"""
)

st.html(
    """
<div class="ops-nav">
  <span class="ops-logo">O</span>
  <span>OpsLens</span>
</div>
<div class="ops-hero">
  <p class="ops-eyebrow">IT support routing</p>
  <h1>Get the right team on the ticket.</h1>
  <p>Describe the issue and OpsLens will suggest the most suitable support team in seconds.</p>
</div>
"""
)

model_path = resolve_model_path()

if model_path is None:
    st.error("The classifier model could not be found. Add opslens_ticket_classifier.joblib to the app folder.")
else:
    left, right = st.columns([1.55, 0.85], gap="large")

    with left:
        st.html(
            """
<div class="ops-card">
  <h2 class="ops-card-title">Describe the ticket</h2>
  <p class="ops-card-copy">Choose a quick example or write your own issue below.</p>
</div>
"""
        )

        example_columns = st.columns(4)
        for column, (label, text) in zip(example_columns, EXAMPLES.items()):
            with column:
                st.button(label, key=f"example-{label}", on_click=use_example, args=(text,))

        description = st.text_area(
            "Ticket description",
            key="ticket",
            height=170,
            max_chars=2000,
            placeholder="What happened, and which system was affected?",
            on_change=clear_prediction,
        )

        if st.button("Suggest support team", type="primary"):
            clear_prediction()
            if not description.strip():
                st.warning("Enter a ticket description first.")
            else:
                model = load_model(str(model_path), model_path.stat().st_mtime_ns)
                prediction = str(model.predict([description.strip()])[0]).lower()
                st.session_state.category = prediction

    with right:
        category = st.session_state.get("category")

        if category and category in TEAMS:
            st.html(
                f"""
<div class="result-panel">
  <div class="result-icon">✓</div>
  <h2>Routing suggestion</h2>
  <p>Based on the ticket details, this issue is best handled by:</p>
  <span class="result-team">{TEAMS[category]}</span>
  <span class="result-note">Review the suggestion before assigning the ticket.</span>
</div>
"""
            )
        else:
            st.html(
                """
<div class="result-panel">
  <div class="result-icon">→</div>
  <h2>Waiting for a ticket</h2>
  <p>Your suggested support team will appear here after you run the classifier.</p>
</div>
"""
            )
