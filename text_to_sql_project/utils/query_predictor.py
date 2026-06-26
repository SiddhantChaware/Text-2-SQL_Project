import os
import sqlite3
import torch
import pickle
from model.t5model import CustomT5Model
from preprocess.preprocessor import Preprocessor
from preprocess.schema_parser import SchemaParser
from model.vocab_builder import Vocab
from model.text2sql_model_wrapper import Text2SQLModel
import json
from  google import genai
from dotenv import load_dotenv
load_dotenv()
with open('data/tables.json') as f:
    tables_data = json.load(f)


class QueryPredictor:
    @staticmethod
    def read_sql_query(sql, db):
        conn = sqlite3.connect(db)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        columns = [desc[0] for desc in cur.description] if cur.description else []
        conn.commit()
        conn.close()
        for row in rows:
            print(row)
        return rows, columns
    @staticmethod
    def get_response(question, asked_text):
        client = genai.Client(api_key=os.getenv("data_model"))
        response = client.models.generate_content(model='gemini-2.5-flash',contents=[asked_text,question])
        return response.text
    @staticmethod
    def get_db(db_name, tables_data):
        for db in tables_data:
            if db['db_id'] == db_name:
                table_names = db['table_names_original']
                column_names = db['column_names_original']

                table_columns = {table_name: [] for table_name in table_names}
                for table_id, col_name in column_names:
                    if table_id == -1:
                        continue
                    table_columns[table_names[table_id]].append(col_name)

                columns = []
                for table_name in table_names:
                    col_list = table_columns[table_name]
                    columns.append(f"Table `{table_name}` has columns: {', '.join(col_list)}")
                schema_info = "\n".join(columns)
                break
        else:
            schema_info = "No schema found for this database."

        asked_text = f"""
    You are an expert in converting natural language questions to SQL queries.
    The SQL database is named `{db_name}` and has the following schema:

    {schema_info}

    Your task:
    - Convert the given user question into a valid SQL query using this schema.
    - Ensure table and column names match exactly as provided in the schema.
    - Do not include triple backticks.
    - Do not include the word 'sql' or any commentary — only return the raw SQL query string.

    Proceed with converting the user question to SQL.
    """
        return asked_text