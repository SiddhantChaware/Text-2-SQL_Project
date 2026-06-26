import pandas as pd

def load_file(uploaded_file):
    name = uploaded_file.name.lower()

    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    elif name.endswith(".xlsx"):
        return pd.read_excel(uploaded_file)
    else:
        raise ValueError("Unsupported file format")


def upload_to_database(conn, df, table_name):
    df.to_sql(table_name, conn, if_exists="replace", index=False)
