# ─────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import warnings
warnings.filterwarnings("ignore")

from dotenv import load_dotenv
import os
import cohere   # ✅ NEW

load_dotenv()
co = cohere.Client(os.getenv("COHERE_API_KEY"))  # ✅ NEW

# ─────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Patient Flow Optimization", layout="wide")

# ─────────────────────────────────────────────────────────────────────
# LOAD DATA (same as yours, shortened for clarity)
# ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    staffing = pd.read_csv("Fact_Staffing.csv")
    deptlogs = pd.read_csv("Fact_DeptLogs.csv")

    staffing.columns = staffing.columns.str.lower()
    deptlogs.columns = deptlogs.columns.str.lower()

    dim_patients = pd.read_csv("Dim_Patients.csv")
    dim_visits = pd.read_csv("Dim_Visits.csv")
    dim_departments = pd.read_csv("Dim_Departments.csv")
    dim_calendar = pd.read_csv("Dim_Calendar.csv")

    dim_patients.columns = dim_patients.columns.str.lower()
    dim_visits.columns = dim_visits.columns.str.lower()
    dim_departments.columns = dim_departments.columns.str.lower()
    dim_calendar.columns = dim_calendar.columns.str.lower()

    dim_departments.rename(columns={"dept_name": "department_name"}, inplace=True)

    df = (deptlogs
        .merge(dim_visits, on="visit_id", how="left")
        .merge(dim_patients, on="patient_id", how="left")
        .merge(dim_departments, on="dept_key", how="left")
    )

    staffing_agg = staffing.groupby("dept_key", as_index=False).agg({
        "nurse_count": "sum",
        "doc_count": "sum"
    })

    df = df.merge(staffing_agg, on="dept_key", how="left")

    df["total_staff"] = df["nurse_count"] + df["doc_count"]
    df["date"] = pd.to_datetime(df["entry_timestamp"]).dt.normalize()

    return df

# ─────────────────────────────────────────────────────────────────────
# 🔥 AI FUNCTIONS (NEW)
# ─────────────────────────────────────────────────────────────────────
def prepare_summary(df):
    return f"""
    Dataset Summary:
    {df.describe().to_string()}

    Columns:
    {list(df.columns)}

    Sample Data:
    {df.head(5).to_string()}
    """

def get_ai_insights(summary, question=None):
    if question:
        prompt = f"""
        You are a hospital data analyst.

        Data:
        {summary}

        Answer with precise insights using numbers:
        {question}
        """
    else:
        prompt = f"""
        You are a hospital data analyst.

        Analyze this dataset and provide:
        - Key insights (with numbers)
        - Patterns
        - Problems
        - Recommendations

        Focus on:
        bed occupancy, wait time, staffing efficiency

        Data:
        {summary}
        """

    response = co.generate(
        model="command",
        prompt=prompt,
        max_tokens=400,
        temperature=0.3
    )

    return response.generations[0].text.strip()

# ─────────────────────────────────────────────────────────────────────
# 🤖 AI PAGE (REPLACED)
# ─────────────────────────────────────────────────────────────────────
def page_ai(df):

    st.title("🤖 AI-Powered Hospital Insights")

    if "chat" not in st.session_state:
        st.session_state.chat = []

    summary = prepare_summary(df)

    # 🔹 Auto Insights
    if st.button("Generate AI Insights"):
        with st.spinner("Analyzing data..."):
            insights = get_ai_insights(summary)
            st.subheader("📊 AI Insights")
            st.write(insights)

    # 🔹 Chat
    user_input = st.chat_input("Ask anything about hospital data...")

    if user_input:
        st.session_state.chat.append(("user", user_input))

        with st.spinner("Thinking..."):
            response = get_ai_insights(summary, user_input)

        st.session_state.chat.append(("bot", response))

    for role, msg in st.session_state.chat:
        with st.chat_message("assistant" if role == "bot" else "user"):
            st.write(msg)

# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────
def main():
    df = load_data()

    page = st.sidebar.radio("Navigation", [
        "AI Insights"
    ])

    if page == "AI Insights":
        page_ai(df)

if __name__ == "__main__":
    main()