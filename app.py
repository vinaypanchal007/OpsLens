
import streamlit as st
import joblib
from pathlib import Path


st.set_page_config(
    page_title = "OpsLens | Ticket Routing classifier by Imarticus",
    layout = 'wide'
)
MODEL_PATH = (
    Path(__file__).resolve().parent/"artifacts"/"opslens_ticket_classifier.joblib"
)

TEAMS = {"application": "Application Support",
         "network":"Network Support",
         "database":"DataBase Support",
         "access":"Access Support"}

EXAMPLES = {
    "VPN drops":"My VPN connection drops every time I join a video call.",
    "Sign-in Blocked":"My Password reset link expired and I cannot sign in.",
    "Portal Freezes":"The Web App freezes when i submit a form.",
    "Query Blocked":"The Database query is waiting for a locked table."
}         
@st.cache_resource

def loaded_model(path,modified_ns):
  artifact = joblib.load(path)
  return artifact['pipeline']  if isinstance(artifact,dict) else artifact

def clear_prediction():
  st.session_state.pop("category",None)

def use_example(text):
  st.session_state.ticket = text
  clear_prediction()

st.html("""
<style>
  .stApp { background: #D8D8D8; }
  .ops-kicker { color: #013220; font-weight: 700; letter-spacing: 0.8em; }
  .ops-heading h1 { color: #013220; }
  .ops-heading p { color: #90EE90; }
</style>

<div class="ops-heading">
  <div class="ops-kicker">OPSLENS/IT SUPPORT</div>
  <h1>which team should handle this ticket?</h1>
  <p>Describe the issue to get a suggested support category.</p>
</div>
""")

if not MODEL_PATH.is_file():
    st.error(f"Model file not found at: {MODEL_PATH}")
else:
    st.subheader("Ticket details")
    st.caption("Choose an example or enter your own ticket")

    for column, (label, text) in zip(st.columns(4), EXAMPLES.items()):
        column.button(label, on_click=use_example, args=(text,))

    description = st.text_area(
        "Ticket Description",
        key="ticket",
        height=150,
        max_chars=2000,
        placeholder="What happened, and which system was affected?",
        on_change=clear_prediction,
    )

    if st.button("suggest category", type="primary"):
        clear_prediction()
        if not description.strip():
            st.warning("Enter a ticket description first.")
        else:
            model = loaded_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
            prediction = model.predict([description.strip()])[0]
            st.session_state.category = str(prediction).lower()

with st.container(key="result"):
    st.subheader("Routing Suggestion")
    category = st.session_state.get("category")

    if category:
        st.success(category.title())
        st.write(f"Suggested Team **{TEAMS[category]}**")
        st.caption("Review the suggestion before assigning the ticket by AI")
    else:
        st.write("Your Suggested category will appear here..")
