import streamlit as st
import json
import pandas as pd
import os
import ast
import matplotlib.pyplot as plt

st.title("JSONL Data Explorer (Hardcoded Path)")

# 🔧 Hardcode your JSONL file path here
FILE_PATH = "/home/prateek/projects/mediqa_2026/mediqa_results_devset_stage3_transcript/stage_3/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs.json"

if not os.path.exists(FILE_PATH):
    st.error(f"File not found: {FILE_PATH}")
else:
    rows = []
    with open(FILE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except:
                pass

    if rows:
        df = pd.DataFrame(rows)

        # ================================
        # 📉 Base filtering
        # ================================
        df = df[df["recall@k_15"] < 100.0]
        df = df.sort_values("recall@k_15")

        # ================================
        # 📉 Missed Gold ID Analysis
        # ================================
        st.write("---")
        st.subheader("Missed Gold ID Analysis")

        if "missed_gold" in df.columns:

            def parse_list(x):
                if isinstance(x, list):
                    return x
                try:
                    return ast.literal_eval(x)
                except:
                    return []

            df["missed_gold_parsed"] = df["missed_gold"].apply(parse_list)

            missed_ids = (
                df.explode("missed_gold_parsed")["missed_gold_parsed"]
                .dropna()
                .astype(str)
            )

            missed_counts = (
                missed_ids.value_counts()
                .rename_axis("missed_gold_id")
                .reset_index(name="count")
            )

            top_k = st.slider(
                "Show top K missed gold IDs",
                min_value=5,
                max_value=50,
                value=20,
                step=5
            )

            top_missed = missed_counts.head(top_k)

            st.subheader("Top Missed Gold IDs (Table)")
            st.dataframe(top_missed, use_container_width=True)

            st.subheader("Top Missed Gold IDs (Bar Chart)")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(top_missed["missed_gold_id"], top_missed["count"])
            ax.set_xlabel("Gold ID")
            ax.set_ylabel("Miss Count")
            ax.set_title("Most Frequently Missed Gold IDs")
            ax.tick_params(axis="x", rotation=45)
            st.pyplot(fig)

        else:
            st.warning("Column `missed_gold` not found in dataframe.")

        # ================================
        # 📌 Preview Mode Selector
        # ================================
        st.write("---")
        st.subheader("Preview Settings")

        preview_mode = st.radio(
            "How much data do you want to show?",
            ("First 10 Rows Only", "Full Data"),
            horizontal=True
        )

        df_preview = df.head(10) if preview_mode == "First 10 Rows Only" else df

        # ================================
        # 📊 Column Selector
        # ================================
        st.subheader("Column Selector")

        selected_cols = st.multiselect(
            "Select columns to display",
            df_preview.columns.tolist(),
            default=df_preview.columns.tolist()
        )

        st.subheader("Data Preview")
        st.dataframe(
            df_preview[selected_cols],
            use_container_width=True,
            hide_index=False
        )

        # ================================
        # 🔍 Row Explorer
        # ================================
        st.write("---")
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
            with st.expander(col, expanded=False):
                st.write(row_data[col])

        # ================================
        # ⬇️ Download
        # ================================
        st.download_button(
            label="Download Filtered CSV",
            data=df[selected_cols].to_csv(index=False),
            file_name="filtered_output.csv",
            mime="text/csv"
        )

    else:
        st.error("No valid JSON lines found in file.")
