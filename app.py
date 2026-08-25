import streamlit as st
import joblib

# Page Configuration

st.set_page_config(
    page_title="SupportIQ",
    page_icon="🤖",
    layout="centered"
)

# Load trained components

vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/svm_model.pkl")
intent_mapping = joblib.load("models/intent_mapping.pkl")

# Reverse mapping: number -> intent
reverse_mapping = {v: k for k, v in intent_mapping.items()}

# Session State

if "history" not in st.session_state:
    st.session_state.history = []

def format_intent(intent):
    return intent.replace("_", " ").title()

# Sidebar

st.sidebar.title("🤖 SupportIQ")

name = st.sidebar.text_input("Your Name")

if name:
    st.sidebar.success(f"Welcome, {name}!")

st.sidebar.markdown("---")
st.sidebar.subheader("About Us")

st.sidebar.write(
    "SupportIQ uses Machine Learning to classify "
    "customer support queries into different intents."
)

st.sidebar.markdown("---")
st.sidebar.subheader("Model")

st.sidebar.write("**Algorithm:** SVM")
st.sidebar.write("**Features:** TF-IDF")
st.sidebar.write(f"**Total Intents:** {len(intent_mapping)}")

st.sidebar.markdown("---")

st.sidebar.subheader("Example Queries")

st.sidebar.write("• Where is my order?")
st.sidebar.write("• I want a refund")
st.sidebar.write("• My payment failed")
st.sidebar.write("• I forgot my password")


# Main UI

st.title("🤖 SupportIQ")
st.write(
    "#### AI-Powered Customer Support Intent Classifier"
)
st.markdown("---")

# User Input

text = st.text_area(
    "Enter your Query",
    placeholder="Example: I want to cancel my order...",
    height=120
)

# Prediction

if st.button("🔍 Classify Query", use_container_width=True):

    if text.strip():

        text_tfidf = vectorizer.transform([text])
        prediction = model.predict(text_tfidf)[0]
        intent = reverse_mapping[prediction]
        formatted_intent = format_intent(intent)

        # Result

        st.markdown("---")
        st.subheader("Prediction")
        st.success(formatted_intent)

        st.session_state.history.append(
            {
                "query": text,
                "intent": formatted_intent
            }
        )

    else:

        st.warning(" Please enter a customer query.")

# Prediction History

if st.session_state.history:

    st.markdown("---")
    st.subheader("Prediction History")
    for item in reversed(st.session_state.history):

        st.markdown(
            f"""
            **Query:** {item["query"]}

            **Intent:** {item["intent"]}
            """
        )

        st.markdown("---")

if st.session_state.history:
    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.rerun()