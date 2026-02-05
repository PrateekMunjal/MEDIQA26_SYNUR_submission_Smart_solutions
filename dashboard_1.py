import streamlit as st
import json
import pandas as pd
import os

st.set_page_config(layout="wide")
st.title("JSONL Data Explorer")

# 🔧 Hardcoded JSONL path
FILE_PATH = "train.jsonl"

# =========================
# Helper: Render Observations
# =========================
def render_observations(obs):
    if obs is None or obs == "":
        st.write("No observations available.")
        return

    # Handle stringified JSON
    if isinstance(obs, str):
        try:
            obs = json.loads(obs)
        except Exception:
            st.error("Observations field is not valid JSON.")
            st.write(obs)
            return

    if not isinstance(obs, list):
        st.write(obs)
        return

    rows = []
    for o in obs:
        value = o.get("value")
        if isinstance(value, list):
            value = ", ".join(value)

        rows.append({
            "Name": o.get("name"),
            "Value": value,
            "Type": o.get("value_type"),
            "ID": o.get("id"),
        })

    obs_df = pd.DataFrame(rows)
    st.dataframe(obs_df, use_container_width=True, hide_index=True)


# =========================
# Load JSONL
# =========================
if not os.path.exists(FILE_PATH):
    st.error(f"File not found: {FILE_PATH}")
    st.stop()

rows = []
with open(FILE_PATH, "r", encoding="utf-8") as f:
    for line in f:
        try:
            rows.append(json.loads(line))
        except Exception:
            pass

if not rows:
    st.error("No valid JSON lines found.")
    st.stop()

df = pd.DataFrame(rows)

# =========================
# Preview Settings
# =========================
st.subheader("Preview Settings")
preview_mode = st.radio(
    "How much data do you want to show?",
    ("First 10 Rows Only", "Full Data"),
    horizontal=True
)

df_preview = df.head(10) if preview_mode == "First 10 Rows Only" else df

st.divider()

# =========================
# Column Selector
# =========================
st.subheader("Column Selector")
selected_cols = st.multiselect(
    "Select columns to display",
    df_preview.columns.tolist(),
    default=df_preview.columns.tolist()
)

# =========================
# Data Preview
# =========================
st.subheader("Data Preview")
st.dataframe(
    df_preview[selected_cols],
    use_container_width=True,
    hide_index=False
)

st.divider()

# =========================
# Row Explorer
# =========================
st.subheader("Row Explorer")
row_id = st.number_input(
    "Enter row index to inspect (full DF)",
    min_value=0,
    max_value=len(df) - 1,
    value=0,
    step=1
)

row_data = df.iloc[row_id]

for col in row_data.index:
    with st.expander(col, expanded=(col == "observations")):
        if col == "observations":
            render_observations(row_data[col])
        else:
            st.write(row_data[col])

# =========================
# Download
# =========================
st.divider()
st.download_button(
    label="Download Filtered CSV",
    data=df[selected_cols].to_csv(index=False),
    file_name="filtered_output.csv",
    mime="text/csv"
)
