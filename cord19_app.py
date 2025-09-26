import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud


# STREAMLIT APP SETUP

st.set_page_config(page_title="CORD-19 Data Explorer", layout="wide")

st.title("CORD-19 Data Explorer")
st.write("Explore, clean, and visualize COVID-19 research metadata.")


# LOAD DATA

@st.cache_data
def load_data():
    df = pd.read_csv("metadata.csv")
    return df

df = load_data()


# PART 1: Exploration

st.header("Part 1: Data Loading & Basic Exploration")

st.subheader("Dataset Preview")
st.dataframe(df.head())

st.subheader("Dataset Dimensions")
st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

st.subheader("Column Data Types")
st.write(df.dtypes)

st.subheader("Missing Values (count)")
st.dataframe(df.isnull().sum())

st.subheader("Basic Statistics (numerical columns)")
st.write(df.describe())


# PART 2: Data Cleaning

st.header(" Part 2: Data Cleaning & Preparation")

# Show missing value percentages
st.subheader("Missing Values (%)")
missing_percent = df.isnull().mean().sort_values(ascending=False) * 100
st.dataframe(missing_percent)

# Drop columns with too many missing values (>50%)
df_cleaned = df.dropna(thresh=len(df) * 0.5, axis=1)

# Fill missing values in key text columns
for col in ["title", "abstract", "journal"]:
    if col in df_cleaned.columns:
        df_cleaned[col] = df_cleaned[col].fillna("")

# Convert publish_time to datetime and extract year
if "publish_time" in df_cleaned.columns:
    df_cleaned["publish_time"] = pd.to_datetime(df_cleaned["publish_time"], errors="coerce")
    df_cleaned["year"] = df_cleaned["publish_time"].dt.year

# Add abstract word count column
if "abstract" in df_cleaned.columns:
    df_cleaned["abstract_word_count"] = df_cleaned["abstract"].apply(lambda x: len(str(x).split()))

# Show cleaned dataset
st.subheader("Cleaned Dataset Preview")
st.dataframe(df_cleaned.head())

st.write(f"Cleaned dataset has {df_cleaned.shape[0]} rows and {df_cleaned.shape[1]} columns.")

# Option to save cleaned data
if st.button("Save Cleaned Data to CSV"):
    df_cleaned.to_csv("metadata_cleaned.csv", index=False)
    st.success("Cleaned dataset saved as metadata_cleaned.csv")


# PART 3: Analysis & Visualization

st.header("Part 3: Data Analysis & Visualization")

#  Publications per year 
st.subheader("Publications Over Time")
if "year" in df_cleaned.columns:
    pubs_per_year = df_cleaned["year"].value_counts().sort_index()
    fig, ax = plt.subplots()
    pubs_per_year.plot(kind="bar", ax=ax)
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Papers")
    ax.set_title("Publications per Year")
    st.pyplot(fig)
else:
    st.warning("No 'year' column available for this analysis.")

# Top publishing journals 
st.subheader("Top Journals Publishing COVID-19 Research")
if "journal" in df_cleaned.columns:
    top_journals = df_cleaned["journal"].value_counts().head(10)
    fig, ax = plt.subplots()
    top_journals.plot(kind="barh", ax=ax)
    ax.set_xlabel("Number of Papers")
    ax.set_ylabel("Journal")
    ax.set_title("Top 10 Journals")
    st.pyplot(fig)
else:
    st.warning("No 'journal' column available for this analysis.")

# Word cloud of titles 
st.subheader("Word Cloud of Paper Titles")
if "title" in df_cleaned.columns:
    all_titles = " ".join(df_cleaned["title"].dropna().astype(str).tolist())
    if all_titles.strip():
        wordcloud = WordCloud(width=800, height=400, background_color="white").generate(all_titles)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)
    else:
        st.warning("No titles available for word cloud.")
else:
    st.warning("No 'title' column available for this analysis.")

# Distribution by source_x (if available) 
st.subheader("Distribution of Papers by Source")
source_col = "source_x" if "source_x" in df_cleaned.columns else None
if source_col:
    source_counts = df_cleaned[source_col].value_counts().head(10)
    fig, ax = plt.subplots()
    source_counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Source")
    ax.set_ylabel("Number of Papers")
    ax.set_title("Top Sources of Papers")
    st.pyplot(fig)
else:
    st.info("No source column available for distribution plot.")
