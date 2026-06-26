import json
from preprocess.schema_parser import SchemaParser
class DataLoader:
    def __init__(self):
        pass

    def load_dataset(self, dataset_path):
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        return data

    def prepare_data(self, dataset_path, preprocessor):
        dataset = self.load_dataset(dataset_path)
        examples = []

        for item in dataset:
            question = item['question']
            db_id = item['db_id']
            sql = item['query']
            schema_tokens = self._generate_schema_tokens(db_id)
            tokens, link_mask = preprocessor.preprocess(db_id, question) 

            examples.append({
                'db_id': db_id,
                'question': question,
                'tokens': tokens,
                'link_mask': link_mask,
                'sql': sql,
                'schema_tokens': schema_tokens
            })

        return examples
    
    def _generate_schema_tokens(self, db_id):
            schema_parser = SchemaParser("data/tables.json")
            schema = schema_parser.get_schema(db_id)
            if schema is None:
                return []
            schema_tokens = []

            for table_name in schema["tables"]:
                schema_tokens.append(table_name.lower())

            for table_name, columns in schema["columns"].items():
                for column_name, _ in columns:
                    schema_tokens.append(f"{table_name}.{column_name.lower()}")

            return schema_tokens