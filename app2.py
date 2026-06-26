import streamlit as st
import pickle
st.write("THIS IS MY SPAM APP")
# Load model
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧"
)


st.markdown(
    """
    <h1 style='text-align:center;'>
    📧 Spam Email Detection System
    </h1>
    """,
    unsafe_allow_html=True
)

st.title("📧 Spam Email Detector")
st.write("Detect whether an email is Spam or Not Spam using Machine Learning.")

email_text = st.text_area(
    "Enter Email Text",
    height=200,
    placeholder="Paste email content here..."
)

if st.button("Check Email"):

    if email_text.strip() == "":
        st.warning("Please enter an email.")
    else:
        transformed = vectorizer.transform([email_text])

        prediction = model.predict(transformed)

        if prediction[0] == 1:
            st.error("🚨 This is a SPAM Email")
        else:
            st.success("✅ This is NOT a Spam Email")

st.markdown("---")
st.write("Model: SVM (98% Accuracy)")