import networkx as nx
import matplotlib.pyplot as plt
import re

def draw_relationship_graph(conn):
    cursor = conn.cursor()
    cursor.execute("SELECT tbl_name, sql FROM sqlite_master WHERE type='table';")
    rows = cursor.fetchall()

    G = nx.DiGraph()

    # Add nodes
    for table, _ in rows:
        G.add_node(table)

    # Extract FKs
    for table, sql in rows:
        if sql and "FOREIGN KEY" in sql:
            matches = re.findall(r"FOREIGN KEY \((.*?)\) REFERENCES (.*?)\((.*?)\)", sql)
            for col, ref_table, ref_col in matches:
                G.add_edge(table, ref_table, label=f"{col} → {ref_col}")

    fig = plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(G, pos, with_labels=True, node_size=3000)
    nx.draw_networkx_edge_labels(G, pos)

    return fig
