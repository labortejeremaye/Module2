import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import google.generativeai as genai
import os
from dotenv import load_dotenv
import snowflake.connector

# ============================================
# 1️⃣ CONFIGURE GEMINI
# ============================================
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("⚠️ GEMINI_API_KEY not found! Add it to your .env file.")
    st.stop()

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.5-flash")

# ============================================
# 2️⃣ CONNECT TO SNOWFLAKE
# ============================================
st.title("📊 Product Intelligence Dashboard (Snowflake + Gemini)")

try:
    conn = snowflake.connector.connect(
        user="Jeremaye",
        password="Jeremayejean_1",
        account="NRGTZXR-VR64720",
        warehouse="COMPUTE_WH",
        database="AVALANCHE_DB",
        schema="AVALANCHE_SCHEMA"
    )

    st.sidebar.success("✅ Connected to Snowflake!")

except Exception as e:
    st.error(f"❌ Connection failed: {e}")
    st.stop()

# ============================================
# 3️⃣ LOAD DATA FROM SNOWFLAKE
# ============================================
query = "SELECT * FROM REVIEWS_WITH_SENTIMENT"

try:
    df = pd.read_sql(query, conn)
    df.columns = df.columns.str.strip().str.upper()
    st.subheader("📁 Data Preview")
    st.dataframe(df.head())
except Exception as e:
    st.error(f"❌ Could not load data from Snowflake: {e}")
    st.stop()

# ============================================
# 4️⃣ PRODUCT FILTER
# ============================================
if "PRODUCT" in df.columns:
    products = df["PRODUCT"].unique()
    selected_products = st.sidebar.multiselect("Select Products:", products, default=list(products))
    filtered_df = df[df["PRODUCT"].isin(selected_products)]
else:
    st.warning("⚠️ 'PRODUCT' column not found. Showing all data.")
    filtered_df = df

# ============================================
# 5️⃣ SENTIMENT VISUALIZATION
# ============================================
if {"SENTIMENT_SCORE"}.issubset(filtered_df.columns):
    st.subheader("💬 Average Sentiment by Product")
    try:
        product_sentiment = filtered_df.groupby("PRODUCT")["SENTIMENT_SCORE"].mean().sort_values()

        fig, ax = plt.subplots()
        product_sentiment.plot(kind="barh", ax=ax)
        ax.set_title("Average Sentiment by Product")
        ax.set_xlabel("Sentiment Score")
        st.pyplot(fig)

    except Exception as e:
        st.warning(f"⚠️ Unable to calculate sentiment scores: {e}")

else:
    st.warning("⚠️ 'SENTIMENT_SCORE' column missing. Cannot show sentiment chart.")

# ============================================
# 6️⃣ DELIVERY ISSUES BY REGION & PRODUCT
# ============================================
if {"REGION", "PRODUCT", "STATUS", "SENTIMENT_SCORE"}.issubset(df.columns):
    st.subheader("🚚 Delivery Issues by Region and Product")

    try:
        grouped_issues = (
            filtered_df.groupby(["REGION", "PRODUCT"])[["STATUS", "SENTIMENT_SCORE"]]
            .first()
            .reset_index()
        )
        st.dataframe(grouped_issues)

    except Exception as e:
        st.warning(f"⚠️ Unable to calculate delivery issues: {e}")

else:
    st.warning("⚠️ Missing REGION, PRODUCT, STATUS, or SENTIMENT_SCORE columns — skipping delivery issues view.")


# ============================================
# 7️⃣ CHATBOT
# ============================================
st.subheader("🤖 Ask Questions About Your Data")

user_question = st.text_input("Enter your question here:")

if user_question:
    with st.spinner("Thinking..."):
        df_string = filtered_df.to_string(index=False)

        prompt = f"""
        You are a data analyst. Use the dataset below to answer questions.

        DATA:
        {df_string}

        QUESTION:
        {user_question}
        """

        try:
            response = model.generate_content([prompt])
            st.write(response.text)
        except Exception as e:
            st.error(f"⚠️ Gemini API Error: {e}")

conn.close()
