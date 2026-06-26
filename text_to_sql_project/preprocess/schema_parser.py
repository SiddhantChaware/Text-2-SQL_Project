import json

class SchemaParser:
    def __init__(self, tables_json_path):
        with open(tables_json_path, 'r') as f:
            self.schema_data = json.load(f)
        
        self.schemas = self._parse_schemas()

    def _parse_schemas(self):
        schemas = {}
        for db in self.schema_data:
            db_id = db['db_id']
            tables = db['table_names_original']
            columns = db['column_names_original']
            column_types = db['column_types']
            primary_keys = db['primary_keys']
            foreign_keys = db['foreign_keys']

            table_dict = {i: table for i, table in enumerate(tables)}
            columns_dict = {}
            for col_id, (table_id, col_name) in enumerate(columns):
                table_name = table_dict.get(table_id, "N/A") if table_id != -1 else "all_tables"
                if table_name not in columns_dict:
                    columns_dict[table_name] = []
                columns_dict[table_name].append((col_name, column_types[col_id]))

            schemas[db_id] = {
                "tables": tables,
                "columns": columns_dict,
                "primary_keys": primary_keys,
                "foreign_keys": foreign_keys
            }

        return schemas

    def get_schema(self, db_id):
        return self.schemas.get(db_id, None)

    def list_databases(self):
        return list(self.schemas.keys())