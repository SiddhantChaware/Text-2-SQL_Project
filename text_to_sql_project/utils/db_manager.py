import sqlite3
import os

class DatabaseManager:
    def __init__(self, db_folder='database'):
        self.db_folder = db_folder
        if not os.path.exists(db_folder):
            os.makedirs(db_folder)
    
    def list_databases(self):
        return [f for f in os.listdir(self.db_folder) if os.path.isdir(os.path.join(self.db_folder, f))]

    def create_database(self, db_name):
        db_path = os.path.join(self.db_folder, db_name)
        if not os.path.exists(db_path):
            os.makedirs(db_path)
            sqlite_path = os.path.join(db_path, f"{db_name}.sqlite")
            conn = sqlite3.connect(sqlite_path)
            conn.close()
            print(f"Database {db_name} created at {sqlite_path}.")
        else:
            print(f"Database {db_name} already exists.")
    
    def create_table(self, db_name, table_name, columns):
        """ columns: list of (col_name, col_type) """
        db_path = os.path.join(self.db_folder, db_name, f"{db_name}.sqlite")
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        
        col_defs = ", ".join([f"{col} {ctype}" for col, ctype in columns])
        query = f"CREATE TABLE IF NOT EXISTS {table_name} ({col_defs});"
        cur.execute(query)
        conn.commit()
        conn.close()

        # Save this query to schema.sql
        schema_path = os.path.join(self.db_folder, db_name, "schema.sql")
        with open(schema_path, "a") as f:
            f.write(query + "\n")
        
        print(f"Table {table_name} created in {db_name}, schema updated.")
    
    def execute_query(self, db_name, query):
        db_path = os.path.join(self.db_folder, db_name, f"{db_name}.sqlite")
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        
        try:
            cur.execute(query)
            if query.strip().lower().startswith('select'):
                results = cur.fetchall()
                return results
            conn.commit()
            return "Query executed successfully."
        except Exception as e:
            return f"Error: {e}"
        finally:
            conn.close()
