from pathlib import Path
import pickle
import joblib
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "spam_classifier.pkl"

st.set_page_config(
    page_title="Email Spam Classifier",
    page_icon="📧",
    layout="centered",
)

st.title("📧 Email Spam Classifier")
st.write("Email ka text paste karo aur check karo ke wo **Spam** hai ya **Not Spam (Ham)**.")


@st.cache_resource
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"File nahi mili: {path}")
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


model = None
try:
    model = load_model(MODEL_PATH)
    st.caption(f"Loaded: `{MODEL_PATH.name}`")
except Exception as e:
    st.error(f"Model load nahi hua: {e}")

samples = {
    "Select a sample...": "",
    "Spam Example": "CONGRATULATIONS! You won a $1000 gift card. Click here to claim your prize now!",
    "Normal Email Example": "Hi Ali, can we reschedule our project meeting to tomorrow at 3 PM?",
}
selected_sample = st.selectbox("Quick Test Samples", list(samples.keys()))

email_text = st.text_area(
    "Email Content",
    value=samples[selected_sample],
    height=200,
    placeholder="Yahan email ka text likho...",
)

if st.button("Classify Email", type="primary"):
    if not email_text.strip():
        st.error("Pehle email ka text enter karo.")
    elif model is None:
        st.error("Model load nahi ho saka; upar wala error check karo.")
    else:
        try:
            pred = model.predict([email_text])[0]
            is_spam = str(pred).lower() in {"1", "spam", "true"}

            st.markdown("---")
            if is_spam:
                st.error("🚨 Result: **SPAM EMAIL**")
            else:
                st.success("✅ Result: **NOT SPAM (HAM)**")

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([email_text])[0]
                confidence = float(max(probs)) * 100
                st.caption(f"Confidence: {confidence:.2f}%")
                st.progress(min(max(float(max(probs)), 0.0), 1.0))

        except Exception as e:
            st.error(f"Prediction mein error aaya: {e}")