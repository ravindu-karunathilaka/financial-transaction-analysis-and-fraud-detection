
import os
import json

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Finance Guard | Intelligence",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. LOAD CSS
# =====================================================

def load_css():

    css_path = "styles/style.css"

    if os.path.exists(css_path):

        with open(css_path, "r", encoding="utf-8") as file:
            css = file.read()

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )

    else:
        st.warning("styles/style.css was not found.")


load_css()


# =====================================================
# 3. FILE PATHS
# =====================================================

DATA_PATH = "Data/raw/AMLNet_August 2025.csv"
IS_SAMPLE = not os.path.exists(DATA_PATH)
if IS_SAMPLE:
    DATA_PATH = "Data/sample/sample.csv"

METRICS_PATH = "models/model_metrics.json"

CONFUSION_PATH = "models/confusion_matrix.json"

FEATURE_PATH = "models/model_features.json"

IMPORTANCE_PATH = "charts/feature_importance.png"


# =====================================================
# 4. LOAD DATASET
# =====================================================

@st.cache_data(show_spinner="Loading financial transaction data...")
def load_data():

    return pd.read_csv(DATA_PATH, usecols=lambda c: c != "metadata")


if not os.path.exists(DATA_PATH):

    st.error("Dataset file not found. Check Data/raw folder.")

    st.stop()


try:

    df = load_data()

except Exception as error:

    st.error(f"Dataset loading failed: {error}")

    st.stop()


if "isFraud" not in df.columns:

    st.error("Required column 'isFraud' is missing.")

    st.stop()


# =====================================================
# 5. DATA STATISTICS
# =====================================================

total_transactions = len(df)

normal_transactions = int(
    (df["isFraud"] == 0).sum()
)

fraud_transactions = int(
    (df["isFraud"] == 1).sum()
)

fraud_rate = (
    fraud_transactions / total_transactions * 100
    if total_transactions else 0
)

normal_rate = (
    normal_transactions / total_transactions * 100
    if total_transactions else 0
)

if "amount" in df.columns:

    total_amount = df["amount"].sum()

    average_amount = df["amount"].mean()

else:

    total_amount = 0

    average_amount = 0


# =====================================================
# 6. HELPER FUNCTIONS
# =====================================================

def metric_card(title, value, description=""):

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def page_heading(label, title, subtitle):

    st.markdown(
        f"""
        <div class="eyebrow">{label}</div>
        <div class="main-title">{title}</div>
        <div class="subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )

    st.write("")


def load_json(path):

    if not os.path.exists(path):
        return None

    try:

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError):

        return None


@st.cache_resource
def load_model():
    return joblib.load("models/fraud_detection_model.pkl")


def style_chart(fig, ax):

    fig.patch.set_facecolor("#111B29")

    ax.set_facecolor("#111B29")

    ax.tick_params(
        colors="#AAB6C7",
        labelsize=9
    )

    ax.xaxis.label.set_color("#AAB6C7")

    ax.yaxis.label.set_color("#AAB6C7")

    ax.title.set_color("#F4F7FC")

    for spine in ax.spines.values():
        spine.set_color("#26384D")

    ax.grid(
        axis="y",
        color="#304054",
        linestyle="--",
        alpha=.45
    )

    ax.set_axisbelow(True)


def find_matrix(data):

    if isinstance(data, list):

        if (
            len(data) == 2
            and all(
                isinstance(row, list) and len(row) == 2
                for row in data
            )
        ):
            return data

    if isinstance(data, dict):

        for key in [
            "confusion_matrix",
            "matrix",
            "cm"
        ]:

            if key in data:

                result = find_matrix(data[key])

                if result is not None:
                    return result

    return None


def format_metric(value):

    try:

        number = float(value)

        if 0 <= number <= 1:
            return f"{number * 100:.2f}%"

        return f"{number:.2f}"

    except (TypeError, ValueError):

        return str(value)


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.markdown("")

    st.markdown("## 💳 FINANCE GUARD")

    st.caption("FRAUD INTELLIGENCE PLATFORM")

    st.divider()

    st.markdown("### NAVIGATION")

    page = st.radio(
        "Select page",
        [
            "Dashboard Overview",
            "Transaction Analytics",
            "Fraud Analysis",
            "Model Performance",
            "Fraud Predictor",
            "Transaction Explorer"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.markdown(
        '<span class="status-dot"></span> Dataset Loaded',
        unsafe_allow_html=True
    )

    st.write("")

    st.caption("DATASET")

    st.write("AMLNet (50k demo sample)" if IS_SAMPLE else "AMLNet (full)")

    st.caption("TOTAL RECORDS")

    st.write(f"{total_transactions:,}")

    st.caption("PROJECT")

    st.write("Educational ML Project")

    st.divider()

    st.caption("FINANCE GUARD")

    st.caption("Financial Intelligence & Analytics")


# =====================================================
# 8. DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    page_heading(
        "FINANCIAL INTELLIGENCE / OVERVIEW",
        "Financial Intelligence Dashboard",
        "Explore transaction activity and financial fraud patterns."
    )

    st.markdown(
        """
        <div class="hero-panel">
            <div class="hero-kicker">WELCOME TO FINANCE GUARD</div>
            <div class="hero-heading">
                Smarter Financial Monitoring.
            </div>
            <div class="hero-description">
                An educational machine learning analytics platform
                for exploring financial transaction patterns and
                labelled fraud activity.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        metric_card(
            "TOTAL TRANSACTIONS",
            f"{total_transactions:,}",
            "All dataset records"
        )

    with col2:

        metric_card(
            "NORMAL TRANSACTIONS",
            f"{normal_transactions:,}",
            f"{normal_rate:.2f}% of records"
        )

    with col3:

        metric_card(
            "FRAUD TRANSACTIONS",
            f"{fraud_transactions:,}",
            "Records labelled as fraud"
        )

    with col4:

        metric_card(
            "FRAUD RATE",
            f"{fraud_rate:.2f}%",
            "Percentage of total records"
        )

    st.write("")

    st.divider()

    # CHARTS

    left, right = st.columns([1.3, 1])

    with left:

        st.subheader("Transaction Distribution")

        fig, ax = plt.subplots(figsize=(8, 4))

        labels = ["Normal", "Fraud"]

        values = [
            normal_transactions,
            fraud_transactions
        ]

        bars = ax.bar(
            labels,
            values,
            color=["#FF922E", "#F06464"],
            width=.48
        )

        ax.set_title("Normal vs Fraud Records", pad=15)

        ax.set_ylabel("Number of Transactions")

        for bar, value in zip(bars, values):

            ax.annotate(
                f"{value:,}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height()
                ),
                ha="center",
                va="bottom",
                color="#F4F7FC",
                fontsize=9
            )

        style_chart(fig, ax)

        st.pyplot(fig, width="stretch")

        plt.close(fig)

    with right:

        st.subheader("Transaction Composition")

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.pie(
            values,
            labels=labels,
            autopct="%1.2f%%",
            startangle=90,
            colors=["#FF922E", "#F06464"],
            textprops={
                "color": "#F4F7FC",
                "fontsize": 9
            },
            wedgeprops={
                "width": .38,
                "edgecolor": "#111B29"
            }
        )

        ax.set_title(
            "Dataset Composition",
            color="#F4F7FC"
        )

        fig.patch.set_facecolor("#111B29")

        st.pyplot(fig, width="stretch")

        plt.close(fig)

    st.divider()

    # FINANCIAL SUMMARY

    st.subheader("Financial Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Transaction Amount",
        f"{total_amount:,.2f}"
    )

    col2.metric(
        "Average Transaction Amount",
        f"{average_amount:,.2f}"
    )

    col3.metric(
        "Dataset Columns",
        f"{len(df.columns):,}"
    )

    st.write("")

    st.subheader("Recent Dataset Records")

    st.dataframe(
        df.head(10),
        width="stretch",
        hide_index=True
    )


# =====================================================
# 9. TRANSACTION ANALYTICS
# =====================================================

elif page == "Transaction Analytics":

    page_heading(
        "ANALYTICS / TRANSACTIONS",
        "Transaction Analytics",
        "Understand transaction types and financial activity."
    )

    if "type" in df.columns:

        st.subheader("Transaction Types")

        type_counts = df["type"].value_counts()

        fig, ax = plt.subplots(figsize=(11, 4))

        ax.bar(
            type_counts.index.astype(str),
            type_counts.values,
            color="#FF922E",
            width=.58
        )

        ax.set_title("Transaction Type Distribution")

        ax.set_ylabel("Transaction Count")

        style_chart(fig, ax)

        st.pyplot(fig, width="stretch")

        plt.close(fig)

        st.subheader("Transaction Type Summary")

        type_summary = (
            df.groupby("type")
            .agg(
                transaction_count=("isFraud", "size"),
                fraud_count=("isFraud", "sum")
            )
            .reset_index()
        )

        type_summary["fraud_rate_percent"] = (
            type_summary["fraud_count"]
            / type_summary["transaction_count"]
            * 100
        ).round(3)

        st.dataframe(
            type_summary,
            width="stretch",
            hide_index=True
        )

    if "amount" in df.columns:

        st.divider()

        st.subheader("Transaction Amount Distribution")

        fig, ax = plt.subplots(figsize=(11, 4))

        ax.hist(
            df["amount"].dropna(),
            bins=40,
            color="#FF922E",
            edgecolor="#111B29"
        )

        ax.set_title("Transaction Amount Histogram")

        ax.set_xlabel("Transaction Amount")

        ax.set_ylabel("Frequency")

        style_chart(fig, ax)

        st.pyplot(fig, width="stretch")

        plt.close(fig)

        st.subheader("Amount Statistics")

        st.dataframe(
            df["amount"].describe().to_frame(),
            width="stretch"
        )


# =====================================================
# 10. FRAUD ANALYSIS
# =====================================================

elif page == "Fraud Analysis":

    page_heading(
        "SECURITY / FRAUD MONITORING",
        "Fraud Analysis",
        "Explore records labelled as fraudulent in the dataset."
    )

    fraud_df = df[df["isFraud"] == 1]

    normal_df = df[df["isFraud"] == 0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Fraud Records",
        f"{len(fraud_df):,}"
    )

    col2.metric(
        "Normal Records",
        f"{len(normal_df):,}"
    )

    col3.metric(
        "Fraud Rate",
        f"{fraud_rate:.3f}%"
    )

    st.divider()

    if "type" in df.columns:

        st.subheader("Fraud Records by Transaction Type")

        fraud_types = fraud_df["type"].value_counts()

        if not fraud_types.empty:

            fig, ax = plt.subplots(figsize=(10, 4))

            ax.bar(
                fraud_types.index.astype(str),
                fraud_types.values,
                color="#F06464",
                width=.55
            )

            ax.set_title("Fraud by Transaction Type")

            ax.set_ylabel("Fraud Count")

            style_chart(fig, ax)

            st.pyplot(fig, width="stretch")

            plt.close(fig)

        else:

            st.info("No fraud records available.")

    if "amount" in df.columns:

        st.divider()

        st.subheader("Fraud Amount Statistics")

        st.dataframe(
            fraud_df["amount"].describe().to_frame(),
            width="stretch"
        )

    st.subheader("Fraud Record Preview")

    st.dataframe(
        fraud_df.head(100),
        width="stretch",
        hide_index=True
    )


# =====================================================
# 11. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    page_heading(
        "MACHINE LEARNING / EVALUATION",
        "Model Performance",
        "Explore the saved evaluation results of the trained model."
    )

    metrics = load_json(METRICS_PATH)

    if metrics is None:

        st.warning(
            "Model metrics file not found. Run model.py first."
        )

    elif isinstance(metrics, dict):

        aliases = {
            "Accuracy": ["accuracy", "accuracy_score"],
            "Precision": ["precision", "precision_score"],
            "Recall": ["recall", "recall_score"],
            "F1 Score": ["f1_score", "f1", "f1-score"]
        }

        found = {}

        for display_name, keys in aliases.items():

            for key in keys:

                if key in metrics:

                    found[display_name] = metrics[key]

                    break

        st.subheader("Model Evaluation Metrics")

        if found:

            columns = st.columns(len(found))

            for column, (name, value) in zip(
                columns,
                found.items()
            ):

                with column:

                    metric_card(
                        name.upper(),
                        format_metric(value),
                        "Time-based test, threshold 0.5"
                    )

        else:

            st.info(
                "Standard evaluation metric keys were not found."
            )

        with st.expander("View saved metrics JSON"):

            st.json(metrics)

    else:

        st.json(metrics)

    st.divider()

    thresholds = load_json("models/thresholds.json")

    if thresholds:
        st.subheader("Decision Threshold")
        th = st.select_slider("Flag as fraud when probability is above",
                              [r["threshold"] for r in thresholds], value=0.5)
        row = next(r for r in thresholds if r["threshold"] == th)
        a, b, c, d = st.columns(4)
        a.metric("Precision", f"{row['precision']:.1%}")
        b.metric("Recall", f"{row['recall']:.1%}")
        c.metric("False alarms", f"{row['false_alarms']:,}")
        d.metric("Missed fraud", f"{row['missed_fraud']:,}")
        st.line_chart(pd.DataFrame(thresholds).set_index("threshold")[["precision", "recall"]])
        st.caption("Time-based test set: the newest 20% of transactions.")
        st.divider()

    st.subheader("Confusion Matrix")

    matrix_data = load_json(CONFUSION_PATH)

    matrix = find_matrix(matrix_data)

    if matrix is not None:

        matrix_df = pd.DataFrame(
            matrix,
            index=["Actual Normal", "Actual Fraud"],
            columns=["Predicted Normal", "Predicted Fraud"]
        )

        st.dataframe(
            matrix_df,
            width="stretch"
        )

        st.caption(
            "Rows represent actual labels; columns represent predicted labels."
        )

    elif matrix_data is not None:

        st.json(matrix_data)

        st.info(
            "Saved confusion matrix is not in the expected 2 × 2 format."
        )

    else:

        st.info("Confusion matrix file not found.")

    st.divider()

    st.subheader("Feature Importance")

    if os.path.exists(IMPORTANCE_PATH):

        st.image(
            IMPORTANCE_PATH,
            width="stretch"
        )

    else:

        st.info("Feature importance chart not found.")

    feature_data = load_json(FEATURE_PATH)

    if feature_data is not None:

        with st.expander("View model feature information"):

            st.json(feature_data)


# =====================================================
# FRAUD PREDICTOR
# =====================================================

elif page == "Fraud Predictor":

    page_heading("MACHINE LEARNING / PREDICTION", "Fraud Predictor",
                 "Enter a transaction and see the model's fraud probability.")

    model = load_model()
    columns = load_json(FEATURE_PATH)

    with st.form("predict"):
        a, b = st.columns(2)
        kind = a.selectbox("Type", sorted(df["type"].unique()))
        category = b.selectbox("Category", sorted(df["category"].unique()),
                               index=sorted(df["category"].unique()).index("Food"))
        amount = a.number_input("Amount", min_value=0.0, value=500.0)
        balance = b.number_input("Balance before", min_value=0.0, value=100000.0)
        when = a.date_input("Date", value=pd.Timestamp("2025-06-15"))
        hour = b.slider("Hour", 0, 23, 12)
        submitted = st.form_submit_button("Check transaction")

    if submitted:
        row = dict.fromkeys(columns, 0)
        row.update({"amount": amount, "oldbalanceOrg": balance,
                    "newbalanceOrig": max(balance - amount, 0), "hour": hour,
                    "day_of_week": when.weekday(), "day_of_month": when.day,
                    "month": when.month, f"type_{kind}": 1, f"category_{category}": 1})
        p = model.predict_proba(pd.DataFrame([row])[columns])[0, 1]
        st.metric("Fraud probability (model score)", f"{p:.1%}")
        st.progress(float(p))
        if p > 0.5:
            st.error("Flagged as suspicious")
        else:
            st.success("Not flagged")
        st.caption("Educational model trained on synthetic data. Not for real decisions.")


# =====================================================
# 12. TRANSACTION EXPLORER
# =====================================================

elif page == "Transaction Explorer":

    page_heading(
        "DATA / TRANSACTION EXPLORER",
        "Transaction Explorer",
        "Search, filter and inspect financial transaction records."
    )

    st.subheader("Search and Filters")

    search = st.text_input(
        "Search transaction",
        placeholder="Enter account name or transaction type..."
    )

    status = st.selectbox(
        "Transaction Status",
        [
            "All Transactions",
            "Normal Only",
            "Fraud Only"
        ]
    )

    filtered_df = df

    if status == "Normal Only":

        filtered_df = filtered_df[
            filtered_df["isFraud"] == 0
        ]

    elif status == "Fraud Only":

        filtered_df = filtered_df[
            filtered_df["isFraud"] == 1
        ]

    if search:

        search_columns = [
            column for column in [
                "nameOrig",
                "nameDest",
                "type"
            ]
            if column in filtered_df.columns
        ]

        if search_columns:

            mask = pd.Series(
                False,
                index=filtered_df.index
            )

            for column in search_columns:

                mask |= (
                    filtered_df[column]
                    .astype(str)
                    .str.contains(
                        search,
                        case=False,
                        na=False,
                        regex=False
                    )
                )

            filtered_df = filtered_df[mask]

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "Matching Transactions",
        f"{len(filtered_df):,}"
    )

    col2.metric(
        "Displayed Records",
        f"{min(len(filtered_df), 1000):,}"
    )

    st.subheader("Transaction Records")

    st.caption(
        "Up to 1,000 rows are displayed at a time."
    )

    st.dataframe(
        filtered_df.head(1000),
        width="stretch",
        height=450,
        hide_index=True
    )

    st.caption("Download is limited to the first 10,000 matching rows.")

    st.download_button(
        "Download Filtered Transactions",
        data=filtered_df.head(10000).to_csv(
            index=False
        ).encode("utf-8"),
        file_name="finance_guard_transactions.csv",
        mime="text/csv"
    )


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <strong style="color:#FF922E;">
            FINANCE GUARD
        </strong>
        <br>
        FINANCIAL FRAUD DETECTION & ANALYTICS PLATFORM
        <br>
        Educational Machine Learning Project | AMLNet Dataset
    </div>
    """,
    unsafe_allow_html=True
)
