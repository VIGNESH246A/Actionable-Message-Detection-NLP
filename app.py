import streamlit as st
import re
import joblib
import pandas as pd

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------
st.set_page_config(
    page_title="Actionable Message Detection",
    page_icon="📩",
    layout="wide"
)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
st.sidebar.title("⚙️ Settings")
model_choice = st.sidebar.radio(
    "Choose Model",
    ["Random Forest (Fast & Interpretable)", "LSTM (Deep Learning)"]
)

show_keywords = st.sidebar.checkbox("Show detected keywords", True)
show_confidence = st.sidebar.checkbox("Show confidence score", True)

st.sidebar.markdown("---")
st.sidebar.caption("NLP Project • Actionable Detection")

# -------------------------------------------------
# MAIN HEADER
# -------------------------------------------------
st.title("📩 Actionable Message Detection")
st.subheader("Customer Support Message Intelligence")

st.info(
    "This app predicts whether a customer message **requires a response** "
    "or is **non-actionable**, using NLP & Machine Learning."
)

# -------------------------------------------------
# TEXT PREPROCESSING
# -------------------------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [w for w in words if len(w) > 2]
    return " ".join(words)

# -------------------------------------------------
# LOAD MODELS
# -------------------------------------------------
@st.cache_resource
def load_models():
    tfidf = joblib.load(
        r"D:\NLP_Project\models\tfidf_vectorizer.pkl"
    )
    rf_model = joblib.load(
        r"D:\NLP_Project\models\random_forest_model.pkl"
    )
    lstm_model = load_model(
        r"D:\NLP_Project\models\lstm_model.h5"
    )
    return tfidf, rf_model, lstm_model

tfidf, rf_model, lstm_model = load_models()

# -------------------------------------------------
# TOKENIZER (FOR LSTM)
# -------------------------------------------------
@st.cache_resource
def build_tokenizer():
    df = pd.read_csv(
        r"D:\NLP_Project\data\messages_cleaned.csv"
    )
    tokenizer = Tokenizer(num_words=5000)
    tokenizer.fit_on_texts(df["clean_message"])
    return tokenizer

tokenizer = build_tokenizer()
MAX_LEN = 20

# -------------------------------------------------
# TABS
# -------------------------------------------------
tab1, tab2 = st.tabs(["🧪 Test Message", "📚 Examples"])

# =================================================
# TAB 1 — MAIN PREDICTION
# =================================================
with tab1:
    user_input = st.text_area(
        "✍️ Enter a customer message",
        height=140,
        placeholder="Eg: My order has not arrived yet, please help"
    )

    col1, col2 = st.columns([1, 3])

    with col1:
        predict_btn = st.button("🔍 Predict")

    with col2:
        st.markdown(
            f"**Selected Model:** `{model_choice}`"
        )

    if predict_btn:
        if user_input.strip() == "":
            st.warning("⚠️ Please enter a message.")
        else:
            with st.spinner("Analyzing message..."):
                cleaned = clean_text(user_input)

                # ---------------- Prediction ----------------
                if model_choice.startswith("Random Forest"):
                    vector = tfidf.transform([cleaned])
                    pred = rf_model.predict(vector)[0]
                    prob = rf_model.predict_proba(vector)[0].max()
                else:
                    seq = tokenizer.texts_to_sequences([cleaned])
                    pad = pad_sequences(seq, maxlen=MAX_LEN)
                    prob = float(lstm_model.predict(pad)[0][0])
                    pred = 1 if prob >= 0.5 else 0

            # ---------------- Result ----------------
            st.markdown("---")

            if pred == 1:
                st.error("🔴 **Actionable Message** — Response Required")
            else:
                st.success("🟢 **Non-Actionable Message** — No Response Needed")

            # ---------------- Confidence ----------------
            if show_confidence:
                st.progress(min(prob, 1.0))
                st.caption(f"Confidence Score: **{prob:.2f}**")

            # ---------------- Keywords ----------------
            if show_keywords:
                detected_words = set(cleaned.split())
                vocab = set(tfidf.get_feature_names_out())
                matched = detected_words.intersection(vocab)

                if matched:
                    st.markdown("**Detected Keywords:**")
                    st.code(", ".join(sorted(matched)))
                else:
                    st.caption("No strong keywords detected from training vocabulary.")

# =================================================
# TAB 2 — EXAMPLES
# =================================================
with tab2:
    st.markdown("### 🔴 Actionable Examples")
    st.code(
        """My order has not arrived yet, please help
I am facing a login issue
My payment failed but money was deducted
The app keeps crashing
How can I reset my password?"""
    )

    st.markdown("### 🟢 Non-Actionable Examples")
    st.code(
        """Thanks for your quick support
Amazing experience overall
I love this product
Just sharing my thoughts
The weather is nice today"""
    )

# -------------------------------------------------
# FOOTER
# -------------------------------------------------
st.markdown("---")
st.caption(
    "Built using NLP, TF-IDF, Random Forest & LSTM • "
    "Actionable Message Detection Project"
)
