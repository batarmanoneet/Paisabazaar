
import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Paisabazaar AI Platform",
    page_icon="💳",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("Paisabazaar_Final_Model.pkl")

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model loading error: {e}")

# ---------------- SESSION STATE ----------------
if "results" not in st.session_state:
    st.session_state.results = None

# ---------------- SIDEBAR ----------------
st.sidebar.title("💳 Paisabazaar")
st.sidebar.caption("AI Credit Intelligence")

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "🏠 Dashboard",
        "🔮 Credit Prediction",
        "📊 Analytics",
        "ℹ️ About"
    ]
)

st.sidebar.divider()
st.sidebar.caption("AI/ML Credit Score System")
st.sidebar.caption("Version 1.0")

# ---------------- DASHBOARD ----------------
if page == "🏠 Dashboard":

    st.title("🏠 Dashboard")
    st.write("Welcome to Paisabazaar AI Credit Analysis Platform")

    st.divider()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("🤖 Model Status", "Active" if model_loaded else "Error")

    with col2:
        count = (
            len(st.session_state.results)
            if st.session_state.results is not None else 0
        )
        st.metric("👥 Customers Analyzed", count)

    with col3:
        st.metric("📈 Platform", "AI Powered")

    st.divider()

    st.subheader("🚀 Quick Actions")

    c1, c2 = st.columns(2)

    with c1:
        st.info("🔮 Credit Prediction\n\nUpload customer data and predict credit scores.")

    with c2:
        st.info("📊 Analytics\n\nView the distribution of predicted credit scores.")

    st.success("Your Paisabazaar AI platform is ready!")

# ---------------- CREDIT PREDICTION ----------------
elif page == "🔮 Credit Prediction":

    st.title("🔮 Credit Score Prediction")
    st.write("Upload a customer CSV file to generate predictions.")

    uploaded_file = st.file_uploader(
        "📁 Upload Customer Dataset",
        type=["csv"]
    )

    if uploaded_file is not None and model_loaded:

        try:
            customer_data = pd.read_csv(uploaded_file)

            st.subheader("📋 Uploaded Dataset")
            st.dataframe(customer_data.head(), use_container_width=True)

            if st.button("🚀 Generate Predictions"):

                predictions = model.predict(customer_data)

                results = customer_data.copy()
                results["Predicted_Credit_Score"] = predictions

                st.session_state.results = results

                st.success("Predictions Generated Successfully!")

        except Exception as e:
            st.error(f"Prediction Error: {e}")

    if st.session_state.results is not None:

        st.subheader("📊 Prediction Results")

        st.dataframe(
            st.session_state.results,
            use_container_width=True
        )

        st.download_button(
            "⬇️ Download Prediction Report",
            st.session_state.results.to_csv(index=False),
            "Paisabazaar_Predictions.csv",
            "text/csv"
        )

# ---------------- ANALYTICS ----------------
elif page == "📊 Analytics":

    st.title("📊 Credit Score Analytics")

    results = st.session_state.results

    if results is not None:

        counts = results["Predicted_Credit_Score"].value_counts()

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Credit Score Distribution")
            st.bar_chart(counts)

        with col2:
            st.subheader("Prediction Summary")
            st.dataframe(
                counts.rename_axis("Credit Score").reset_index(name="Customers"),
                use_container_width=True
            )

    else:
        st.info("Generate predictions first to view analytics.")

# ---------------- ABOUT ----------------
elif page == "ℹ️ About":

    st.title("ℹ️ About Paisabazaar AI")

    st.write("""
    Paisabazaar AI Credit Analysis Platform is an educational
    machine learning prototype designed to predict customer
    credit score categories.

    **Project Features**

    - Machine Learning based credit score prediction
    - CSV dataset upload
    - Automated prediction results
    - Analytics and visual reports
    - Downloadable prediction reports

    **Technology Stack**

    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Joblib
    """)

    st.info("Educational ML Prototype | Paisabazaar")
