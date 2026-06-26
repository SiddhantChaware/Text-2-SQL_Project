import os
import sqlite3
import pandas as pd
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.styles import Alignment

DATABASE_DIR = "database"

def list_databases():
    """Lists all database names in the Spider dataset."""
    return [db for db in os.listdir(DATABASE_DIR) if os.path.isdir(os.path.join(DATABASE_DIR, db))]

spider_databases = list_databases()

def get_database_paths():
    """Retrieve paths of all SQLite databases in the Spider dataset."""
    db_paths = {}
    for db_name in spider_databases:
        db_path = os.path.join(DATABASE_DIR, db_name, f"{db_name}.sqlite")
        if os.path.exists(db_path):
            db_paths[db_name] = db_path
    return db_paths

db_paths = get_database_paths()

def list_tables(db_name):
    """Fetch all tables in a given database."""
    if db_name not in db_paths:
        return []

    conn = sqlite3.connect(db_paths[db_name])
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    conn.close()
    return [table[0] for table in tables]

all_tables = {db: list_tables(db) for db in db_paths}

def get_table_schema(db_name, table_name):
    """Retrieve the schema of a specific table."""
    if db_name not in db_paths:
        return None

    conn = sqlite3.connect(db_paths[db_name])
    cursor = conn.cursor()
    cursor.execute(f"PRAGMA table_info({table_name});")
    schema = cursor.fetchall()
    conn.close()

    return [{"Database": db_name, "Table": table_name, "Column ID": col[0], "Column Name": col[1], "Data Type": col[2]} for col in schema]

schema_data = []
for db, tables in all_tables.items():
    for table in tables:
        schema_data.extend(get_table_schema(db, table))

df = pd.DataFrame(schema_data)

# Save to an Excel file with merged cells
wb = Workbook()
ws = wb.active
ws.title = "Database Schema"

# Write headers
headers = ["Database", "Table", "Column ID", "Column Name", "Data Type"]
ws.append(headers)

# Write data
for row in dataframe_to_rows(df, index=False, header=False):
    ws.append(row)

# Merging duplicate database and table names
col_database, col_table = 1, 2  # Column indices for database and table names
prev_db, prev_table = None, None
start_db_row, start_table_row = None, None

for row in range(2, ws.max_row + 1):  # Start from second row (after headers)
    current_db = ws.cell(row=row, column=col_database).value
    current_table = ws.cell(row=row, column=col_table).value

    # Merge database names
    if current_db == prev_db:
        ws.cell(row=row, column=col_database).value = None  # Remove duplicate values
    else:
        if start_db_row and start_db_row != row - 1:
            ws.merge_cells(start_row=start_db_row, start_column=col_database, end_row=row - 1, end_column=col_database)
        start_db_row = row

    # Merge table names
    if current_table == prev_table:
        ws.cell(row=row, column=col_table).value = None  # Remove duplicate values
    else:
        if start_table_row and start_table_row != row - 1:
            ws.merge_cells(start_row=start_table_row, start_column=col_table, end_row=row - 1, end_column=col_table)
        start_table_row = row

    prev_db, prev_table = current_db, current_table

# Final merge for last group
if start_db_row and start_db_row != ws.max_row:
    ws.merge_cells(start_row=start_db_row, start_column=col_database, end_row=ws.max_row, end_column=col_database)
if start_table_row and start_table_row != ws.max_row:
    ws.merge_cells(start_row=start_table_row, start_column=col_table, end_row=ws.max_row, end_column=col_table)

# Center-align merged cells
for col in [col_database, col_table]:
    for row in range(2, ws.max_row + 1):
        cell = ws.cell(row=row, column=col)
        cell.alignment = Alignment(horizontal="center", vertical="center")

# Save to Excel
wb.save("spider_database_schemas.xlsx")
print("Schema information saved to 'spider_database_schemas.xlsx'")