import streamlit as st
import os
import sqlite3
import json
import pandas as pd
from utils.query_predictor import QueryPredictor
from dotenv import load_dotenv
load_dotenv()
with open('data/tables.json') as f:
    tables_data = json.load(f)

import re

def get_db_schema(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()

    schema = {}

    for (table_name,) in tables:
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        schema[table_name] = [
            {"name": col[1], "type": col[2]} #"notnull": col[3], "default": col[4]
            for col in columns
        ]

    conn.close()
    return schema


def extract_sql_query(text):
    pattern = re.compile(r"(SELECT|INSERT|UPDATE|DELETE|WITH|CREATE|DROP|ALTER)[\s\S]*?;", re.IGNORECASE)
    match = pattern.search(text)
    if match:
        return match.group(0)
    else:
        pattern_no_semicolon = re.compile(r"(SELECT|INSERT|UPDATE|DELETE|WITH|CREATE|DROP|ALTER)[\s\S]*", re.IGNORECASE)
        match = pattern_no_semicolon.search(text)
        if match:
            return match.group(0)
    return text.strip()

query_pred = QueryPredictor()
st.set_page_config(page_title="Ask Database")

st.header("Text-to-SQL Project")

db_files = [f.name for f in os.scandir("database/") if f.is_dir()]
selected_db = st.selectbox("Select a Database", db_files)

question = st.text_input("Your question:", key="input")

submit = st.button("Generate & Run Ques")
if selected_db:
    db_path = f"database/{selected_db}/{selected_db}.sqlite"
    schema = get_db_schema(db_path)

    # st.subheader(f" Database Schema: `{selected_db}`")

    # for table, cols in schema.items():
    #     with st.expander(f" Table: {table}", expanded=False):
    #         st.table(cols)
    with st.sidebar:
        st.header(f" Database Schema: `{selected_db}`")

        for table, cols in schema.items():
            with st.expander(f"{table}", expanded=False):
                st.table(cols)
    # for table, cols in schema.items():
    #     st.markdown(f"### {table}")
    #     st.table(cols)


if submit:
    if question=="":
        st.error(f"Write Valid Question")
        exit(0)
    db_path = f"database/{selected_db}/{selected_db}.sqlite"
    asked_text = query_pred.get_db(selected_db, tables_data)
    output = query_pred.get_response(question, asked_text)
    # print(output)
    output = extract_sql_query(output)
    output = output.strip('` \n\t')
    st.subheader("Generated SQL:")
    st.text(output)

    try:
        print(db_path)
        rows, columns = query_pred.read_sql_query(output, db_path)
        st.subheader("Query Result")
        if not rows:
            st.warning("Query ran successfully but returned no rows.")
        else:
            result_df = pd.DataFrame(rows, columns=columns if columns else None)
            st.dataframe(result_df, use_container_width=True)
            st.caption(f"{len(result_df)} row(s) returned")
            csv_bytes = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download results as CSV",
                data=csv_bytes,
                file_name=f"{selected_db}_query_result.csv",
                mime="text/csv",
            )
    except Exception as e:
        st.error(f"Error executing query: {e}")