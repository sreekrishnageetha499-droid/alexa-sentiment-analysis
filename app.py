import pickle
import streamlit as st

st.set_page_config(page_title="Alexa Review Sentiment", page_icon="🔊")

@st.cache_resource
def load_model():
    with open("sentiment_pipeline.pkl", "rb") as f:
        return pickle.load(f)

pipe = load_model()

st.title("Amazon Alexa Review Sentiment")
st.write("Type a review and the model will predict whether it is positive or negative.")

text = st.text_area("Review text", height=150)

if st.button("Predict"):
    if not text.strip():
        st.warning("Please enter a review first.")
    else:
        pred = pipe.predict([text])[0]
        proba = pipe.predict_proba([text])[0]
        label = "Positive" if pred == 1 else "Negative"
        confidence = proba.max() * 100

        if pred == 1:
            st.success(f"{label} ({confidence:.1f}% confidence)")
        else:
            st.error(f"{label} ({confidence:.1f}% confidence)")

st.caption("Model: Bag-of-words + Logistic Regression. Known limitation: negation such as 'not bad' can be misclassified.")
# test change
