"""
Exploratory Data Analysis (EDA) App using Streamlit
This app loads the Iris dataset and provides interactive visualizations
for exploratory data analysis.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Page configuration
st.set_page_config(
    page_title="Iris EDA",
    page_icon="🌸",
    layout="wide"
)

# Title and description
st.title("🌸 Iris Dataset - Exploratory Data Analysis")
st.markdown("Explore the Iris dataset with interactive visualizations and statistics.")

# Load the Iris dataset
iris_data = load_iris()
iris_df = pd.DataFrame(
    data=iris_data.data,
    columns=iris_data.feature_names
)
iris_df['species'] = iris_data.target_names[iris_data.target]

st.divider()

# Section 1: Display first rows of data
st.subheader("📊 Dataset Preview")
st.write("First 10 rows of the Iris dataset:")
st.dataframe(iris_df.head(10), use_container_width=True)

st.write(f"**Dataset shape:** {iris_df.shape[0]} rows × {iris_df.shape[1]} columns")

st.divider()

# Section 2: Summary statistics
st.subheader("📈 Summary Statistics")
st.write("Descriptive statistics for numeric columns:")
summary_stats = iris_df.describe()
st.dataframe(summary_stats, use_container_width=True)

st.divider()

# Section 3: Column selection and histogram
st.subheader("📉 Histogram Analysis")

# Get numeric columns (exclude the species column which is categorical)
numeric_columns = iris_df.select_dtypes(include=[np.number]).columns.tolist()

# User selects a numeric column for histogram
selected_column_histogram = st.selectbox(
    "Select a numeric column for histogram:",
    numeric_columns
)

# Create histogram
fig_histogram, ax_histogram = plt.subplots(figsize=(10, 5))
ax_histogram.hist(iris_df[selected_column_histogram], bins=20, color='skyblue', edgecolor='black')
ax_histogram.set_xlabel(selected_column_histogram)
ax_histogram.set_ylabel("Frequency")
ax_histogram.set_title(f"Distribution of {selected_column_histogram}")
ax_histogram.grid(axis='y', alpha=0.3)
st.pyplot(fig_histogram)

st.divider()

# Section 4: Scatter plot with column selection
st.subheader("🔍 Scatter Plot Analysis")

# Create two columns for scatter plot column selection
col1, col2 = st.columns(2)

with col1:
    x_column = st.selectbox(
        "Select X-axis column:",
        numeric_columns,
        key="x_scatter"
    )

with col2:
    y_column = st.selectbox(
        "Select Y-axis column:",
        numeric_columns,
        index=1 if len(numeric_columns) > 1 else 0,
        key="y_scatter"
    )

# Create scatter plot with species color coding
fig_scatter, ax_scatter = plt.subplots(figsize=(10, 6))

# Get unique species and assign colors
species_unique = iris_df['species'].unique()
colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}

for species in species_unique:
    species_data = iris_df[iris_df['species'] == species]
    ax_scatter.scatter(
        species_data[x_column],
        species_data[y_column],
        label=species,
        alpha=0.6,
        s=100,
        color=colors.get(species, 'gray')
    )

ax_scatter.set_xlabel(x_column)
ax_scatter.set_ylabel(y_column)
ax_scatter.set_title(f"{y_column} vs {x_column}")
ax_scatter.legend(title="Species")
ax_scatter.grid(alpha=0.3)
st.pyplot(fig_scatter)

st.divider()

# Additional information
st.subheader("ℹ️ Dataset Information")
st.write(f"**Number of species:** {iris_df['species'].nunique()}")
st.write(f"**Species:** {', '.join(iris_df['species'].unique())}")
st.write(f"**Numeric features:** {', '.join(numeric_columns)}")

st.info("💡 **Tip**: Use the dropdowns above to explore different combinations of features in the histogram and scatter plot.")
