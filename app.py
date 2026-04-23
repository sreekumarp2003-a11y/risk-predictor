import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

st.set_page_config(page_title="Random Forest Risk Classifier", layout="wide")

st.title("Risk Prediction using Random Forest")

# -----------------------------
# File Upload
# -----------------------------
file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])

if file is None:
    st.info("Please upload a dataset to proceed")
    st.stop()

# Read file
if file.name.endswith(".csv"):
    df = pd.read_csv(file)
else:
    df = pd.read_excel(file)

st.subheader("Dataset Preview")
st.dataframe(df.head(), use_container_width=True)

# -----------------------------
# Select Target Column
# -----------------------------
target = st.selectbox("Select Target Column (Label)", df.columns)

X = df.drop(columns=[target])
y = df[target]

# -----------------------------
# Preprocessing
# -----------------------------
# Encode target
le = LabelEncoder()
y = le.fit_transform(y.astype(str))

# One-hot encoding for features
X = pd.get_dummies(X)

# Align columns for prediction later
feature_columns = X.columns

# -----------------------------
# Train Model
# -----------------------------
test_size = st.slider("Test Size", 0.1, 0.4, 0.2)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)

st.success(f"Model Accuracy: {accuracy:.2f}")

st.subheader("Classification Report")
y_pred = model.predict(X_test)
st.text(classification_report(y_test, y_pred))

# -----------------------------
# Feature Importance
# -----------------------------
st.subheader("Feature Importance")

importances = pd.Series(model.feature_importances_, index=feature_columns)
importances = importances.sort_values(ascending=False)

st.bar_chart(importances.head(10))

# -----------------------------
# Predict New Data
# -----------------------------
st.subheader("Predict New User")

input_data = {}

cols = st.columns(2)

for i, col in enumerate(feature_columns):
    col_box = cols[i % 2]

    input_data[col] = col_box.number_input(col, value=0.0)

if st.button("Predict"):
    input_df = pd.DataFrame([input_data])

    # Ensure same column order
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    prediction = model.predict(input_df)
    result = le.inverse_transform(prediction)

    st.success(f"Predicted Class: {result[0]}")

# -----------------------------
# Download Processed Data
# -----------------------------
st.subheader("Download Data")

df_out = df.copy()
df_out["Predicted"] = le.inverse_transform(model.predict(X))

csv = df_out.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Predictions",
    data=csv,
    file_name="predictions.csv",
    mime="text/csv"
)
