import streamlit as st
import pandas as pd
import pickle
import plotly.express as px


st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)


st.markdown("""
<style>

.main {
    background-color: #f8fafc;
}

h1 {
    text-align: center;
    color: #1e3a8a;
}

[data-testid="metric-container"] {
    background-color: white;
    border: 1px solid #e5e7eb;
    padding: 15px;
    border-radius: 15px;
    box-shadow: 0px 3px 10px rgba(0,0,0,0.08);
}

</style>
""", unsafe_allow_html=True)


st.title("📊 Customer Segmentation Dashboard")

st.markdown(
    """
    <h4 style='text-align:center;color:gray'>
    K-Means Clustering using Mall Customer Dataset
    </h4>
    """,
    unsafe_allow_html=True
)

st.divider()

df = pd.read_csv("data/Mall_Customers.csv")

with open("models/kmeans_model.pkl", "rb") as file:
    kmeans = pickle.load(file)

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]

df["Cluster"] = kmeans.predict(X)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "👥 Total Customers",
        len(df)
    )

with col2:
    st.metric(
        "💰 Avg Income",
        round(df["Annual Income (k$)"].mean(), 2)
    )

with col3:
    st.metric(
        "🛒 Avg Spending",
        round(df["Spending Score (1-100)"].mean(), 2)
    )

with col4:
    st.metric(
        "📌 Total Clusters",
        len(df["Cluster"].unique())
    )

st.divider()

st.subheader("📈 Customer Segmentation")

fig = px.scatter(
    df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color=df["Cluster"].astype(str),
    hover_data=["CustomerID"],
    title="Customer Segments",
    height=600
)

fig.update_layout(
    template="plotly_white"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

col1, col2 = st.columns(2)

cluster_count = df["Cluster"].value_counts()

with col1:

    st.subheader("🥧 Cluster Distribution")

    pie = px.pie(
        values=cluster_count.values,
        names=cluster_count.index,
        hole=0.4
    )

    st.plotly_chart(
        pie,
        use_container_width=True
    )

with col2:

    st.subheader("📊 Customers per Cluster")

    bar = px.bar(
        x=cluster_count.index,
        y=cluster_count.values,
        labels={
            "x": "Cluster",
            "y": "Customers"
        }
    )

    st.plotly_chart(
        bar,
        use_container_width=True
    )

st.divider()
col1, col2 = st.columns(2)

with col1:

    st.subheader("💰 Income Distribution")

    income_fig = px.box(
        df,
        x="Cluster",
        y="Annual Income (k$)",
        color="Cluster"
    )

    st.plotly_chart(
        income_fig,
        use_container_width=True
    )

with col2:

    st.subheader("🛒 Spending Score Distribution")

    spend_fig = px.box(
        df,
        x="Cluster",
        y="Spending Score (1-100)",
        color="Cluster"
    )

    st.plotly_chart(
        spend_fig,
        use_container_width=True
    )

st.divider()

st.subheader("📋 Cluster Summary")

summary = df.groupby("Cluster").agg({
    "Annual Income (k$)": "mean",
    "Spending Score (1-100)": "mean",
    "CustomerID": "count"
})

summary.rename(
    columns={
        "CustomerID": "Customers"
    },
    inplace=True
)

st.dataframe(
    summary,
    use_container_width=True
)

st.divider()

st.subheader("📈 Business Insights")

for cluster in sorted(df["Cluster"].unique()):

    avg_income = round(
        df[df["Cluster"] == cluster]["Annual Income (k$)"].mean(),
        2
    )

    avg_spending = round(
        df[df["Cluster"] == cluster]["Spending Score (1-100)"].mean(),
        2
    )

    customers = len(
        df[df["Cluster"] == cluster]
    )

    st.info(
        f"""
        Cluster {cluster}

        • Average Income: {avg_income} k$

        • Average Spending Score: {avg_spending}

        • Total Customers: {customers}
        """
    )

st.divider()

st.subheader("🎯 Predict Customer Segment")

col1, col2 = st.columns(2)

with col1:
    income = st.slider(
        "Annual Income (k$)",
        min_value=10,
        max_value=150,
        value=60
    )

with col2:
    spending = st.slider(
        "Spending Score (1-100)",
        min_value=1,
        max_value=100,
        value=50
    )

if st.button("Predict Segment"):

    cluster = kmeans.predict(
        [[income, spending]]
    )[0]

    st.success(
        f"✅ Predicted Customer Cluster: {cluster}"
    )

st.divider()

with st.expander("📂 View Complete Dataset"):

    st.dataframe(
        df,
        use_container_width=True
    )
st.subheader("📥 Download Report")

csv = df.to_csv(index=False)

st.download_button(
    label="Download Clustered Dataset",
    data=csv,
    file_name="CustomerSegmentationReport.csv",
    mime="text/csv"
)
st.markdown("---")

st.markdown(
    """
    <center>
    <b>Machine Learning Project</b><br>
    Customer Segmentation using K-Means Clustering
    </center>
    """,
    unsafe_allow_html=True
)