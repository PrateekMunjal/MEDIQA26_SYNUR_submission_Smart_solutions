import streamlit as st
import json
import pandas as pd
import os

st.title("JSONL Data Explorer (Hardcoded Path)")

# 🔧 Hardcode your JSONL file path here
FILE_PATH = "/home/prateek/projects/mediqa_2026/mediqa_results_devset_stage3_transcript_1/stage_3/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs.json"
# "/home/prateek/projects/mediqa_2026/mediqa_results/stage_3/run_1/Kimi-K2-Instruct/zero_shot_cot/raw_llm_outputs.json"
# "/home/prateek/projects/llm_evals/reasoning_or_memorization/run_1/math500/prompt_frac_1.0/Qwen2.5-Math-7B-Instruct/post_processed_outputs.json"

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

        df = df[df['recall@k_15'] < 100.0]
        df = df.sort_values('recall@k_15')

        # ================================
        # 📌 NEW: Preview Mode Selector
        # ================================
        st.subheader("Preview Settings")
        preview_mode = st.radio(
            "How much data do you want to show?",
            ("First 10 Rows Only", "Full Data"),
            horizontal=True
        )

        if preview_mode == "First 10 Rows Only":
            df_preview = df.head(10)
        else:
            df_preview = df

        st.write("---")

        # Column Selector
        st.subheader("Column Selector")
        selected_cols = st.multiselect(
            "Select columns to display",
            df_preview.columns.tolist(),
            default=df_preview.columns.tolist()
        )

        # Data Preview
        st.subheader("Data Preview")
        st.dataframe(
            df_preview[selected_cols],
            use_container_width=True,
            hide_index=False
        )

        st.write("---")

        # Row Explorer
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

        # Download Button
        st.download_button(
            label="Download Filtered CSV",
            data=df[selected_cols].to_csv(index=False),
            file_name="filtered_output.csv",
            mime="text/csv"
        )

    else:
        st.error("No valid JSON lines found in file.")
