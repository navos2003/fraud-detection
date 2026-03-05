import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
import os

st.set_page_config(page_title="Fraud Detection App", layout="wide", page_icon="🔍")

st.title("🔍 Fraud Detection System")
st.markdown("**Unsupervised anomaly detection using Isolation Forest on BankSim transaction data**")
st.markdown("---")

# ── Sidebar controls ──────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Model Settings")
contamination = st.sidebar.slider(
    "Contamination Rate (expected % of fraud)",
    min_value=0.01, max_value=0.15, value=0.05, step=0.01,
    help="Percentage of transactions expected to be fraudulent"
)
n_estimators = st.sidebar.slider("Number of Trees", 50, 200, 100, step=10)
sample_size = st.sidebar.slider("Sample Size (rows)", 10000, 50000, 50000, step=10000)

st.sidebar.markdown("---")
st.sidebar.markdown("**Tech Stack**")
st.sidebar.markdown("🐍 Python · Scikit-learn · Pandas")
st.sidebar.markdown("☁️ AWS S3 · 🗄️ SQLite · 📊 Plotly")
st.sidebar.markdown("🚀 Streamlit Cloud")

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data(n):
    """
    In production this loads from AWS S3:
        import boto3, io
        s3 = boto3.client('s3')
        obj = s3.get_object(Bucket='your-bucket', Key='banksim.csv')
        df = pd.read_csv(io.BytesIO(obj['Body'].read()))

    For local dev we generate a realistic synthetic dataset.
    Replace the block below with the S3 snippet above once your bucket is set up.
    """
    np.random.seed(42)
    categories = ["Travel", "Food", "Electronics", "Entertainment", "Health",
                  "Shopping", "Utilities", "Transport"]
    genders     = ["M", "F"]
    merchants   = [f"Merchant_{i}" for i in range(1, 51)]

    fraud_mask  = np.random.rand(n) < 0.05          # ~5 % fraud
    amounts     = np.where(
        fraud_mask,
        np.random.uniform(500, 3000, n),             # fraud = high amounts
        np.random.uniform(5,   500,  n)
    )
    df = pd.DataFrame({
        "hour":           np.random.randint(0, 24, n),
        "customer":       [f"C{str(i).zfill(6)}" for i in np.random.randint(1, 10000, n)],
        "age":            np.random.randint(18, 75, n),
        "gender":         np.random.choice(genders, n),
        "merchant":       np.random.choice(merchants, n),
        "category":       np.random.choice(categories, n),
        "amount":         np.round(amounts, 2),
        "fraud":          fraud_mask.astype(int),
    })
    return df

@st.cache_data
def run_model(df, contamination, n_estimators):
    features = df[["amount", "age", "hour"]].copy()
    # encode category as numeric
    features["category_code"] = pd.Categorical(df["category"]).codes

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=42
    )
    df = df.copy()
    df["anomaly_score"] = model.fit_predict(features)
    df["fraud_predicted"] = (df["anomaly_score"] == -1).astype(int)
    df["anomaly_score_raw"] = model.decision_function(features)
    return df

@st.cache_data
def save_to_sqlite(df):
    conn = sqlite3.connect(":memory:")
    df.to_sql("transactions", conn, if_exists="replace", index=False)
    return conn

# ── Load & run ────────────────────────────────────────────────────────────────
with st.spinner("Loading data and running Isolation Forest..."):
    df_raw  = load_data(sample_size)
    df      = run_model(df_raw, contamination, n_estimators)
#    conn    = save_to_sqlite(df)

# ── KPI row ───────────────────────────────────────────────────────────────────
total        = len(df)
flagged      = df["fraud_predicted"].sum()
fraud_pct    = flagged / total * 100
avg_fraud_amt = df[df["fraud_predicted"] == 1]["amount"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", f"{total:,}")
c2.metric("Flagged as Fraud",   f"{flagged:,}")
c3.metric("Fraud Rate",         f"{fraud_pct:.2f}%")
c4.metric("Avg Fraud Amount",   f"${avg_fraud_amt:,.2f}")

st.markdown("---")

# ── Charts ────────────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("🏪 Fraud by Category")
    cat_fraud = (
        df.groupby("category")["fraud_predicted"]
        .sum()
        .reset_index()
        .sort_values("fraud_predicted", ascending=False)
    )
    fig1 = px.bar(
        cat_fraud, x="category", y="fraud_predicted",
        color="fraud_predicted", color_continuous_scale="Reds",
        labels={"fraud_predicted": "Flagged Transactions"}
    )
    fig1.update_layout(showlegend=False)
    st.plotly_chart(fig1, use_container_width=True)

with col2:
    st.subheader("💰 Transaction Amount Distribution")
    fig2 = px.histogram(
        df, x="amount", color="fraud_predicted",
        nbins=60, barmode="overlay",
        color_discrete_map={0: "#3498db", 1: "#e74c3c"},
        labels={"fraud_predicted": "Fraud (1=Yes)"}
    )
    st.plotly_chart(fig2, use_container_width=True)

col3, col4 = st.columns(2)

with col3:
    st.subheader("👤 Fraud by Age Group")
    df["age_group"] = pd.cut(df["age"], bins=[18,30,40,50,60,75],
                              labels=["18-30","31-40","41-50","51-60","61-75"])
    age_fraud = (
        df.groupby("age_group", observed=True)["fraud_predicted"]
        .sum().reset_index()
    )
    fig3 = px.bar(
        age_fraud, x="age_group", y="fraud_predicted",
        color="fraud_predicted", color_continuous_scale="Oranges",
        labels={"fraud_predicted": "Flagged Transactions"}
    )
    fig3.update_layout(showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

with col4:
    st.subheader("📊 Anomaly Score Distribution")
    fig4 = px.histogram(
        df, x="anomaly_score_raw", color="fraud_predicted",
        nbins=50, barmode="overlay",
        color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
        labels={"anomaly_score_raw": "Anomaly Score", "fraud_predicted": "Fraud"}
    )
    fig4.add_vline(x=0, line_dash="dash", line_color="black",
                   annotation_text="Decision Boundary")
    st.plotly_chart(fig4, use_container_width=True)

st.markdown("---")

# ── SQL query explorer ────────────────────────────────────────────────────────
st.subheader("🗄️ SQL Query Explorer")
st.markdown("Query the flagged transactions directly using SQL (powered by SQLite):")

default_query = """SELECT customer, category, amount, hour, merchant
FROM transactions
WHERE fraud_predicted = 1
ORDER BY amount DESC
LIMIT 50"""

query = st.text_area("Enter SQL Query:", value=default_query, height=120)

if st.button("▶️ Run Query"):
    try:
        temp_conn = sqlite3.connect(":memory:")
        df.to_sql("transactions", temp_conn, if_exists="replace", index=False)
        result = pd.read_sql_query(query, temp_conn)
        temp_conn.close()
        st.dataframe(result, use_container_width=True)
    except Exception as e:
        st.error(f"SQL Error: {e}")

st.markdown("---")

# ── Flagged transactions table ────────────────────────────────────────────────
st.subheader("🚨 Flagged Transactions")
flagged_df = df[df["fraud_predicted"] == 1][
    ["customer", "hour", "amount", "category", "gender", "age", "merchant", "anomaly_score_raw"]
].sort_values("anomaly_score_raw").head(100)
flagged_df.columns = ["Customer", "Hour", "Amount ($)", "Category", "Gender", "Age", "Merchant", "Anomaly Score"]
st.dataframe(flagged_df, use_container_width=True)

st.markdown("---")
st.caption("💡 In production, raw data is loaded from AWS S3 and results are stored back to S3. "
           "Swap the load_data() function with the S3 snippet shown in the comments.")
