import re
import nltk
# nltk.download('wordnet')
# nltk.download('omw-1.4')
from nltk.stem import WordNetLemmatizer

class Preprocessor:
    def __init__(self, schema_parser):
        self.schema_parser = schema_parser
        self.lemmatizer = WordNetLemmatizer()

    def normalize_question(self, question):
        question = question.lower()
        question = re.sub(r'[^\w\s]', '', question)
        return question

    def tokenize(self, sentence):
        return sentence.split()

    def lemmatize_tokens(self, tokens):
        return [self.lemmatizer.lemmatize(token) for token in tokens]

    # def schema_linking(self, db_id, question_tokens):
    #     schema = self.schema_parser.get_schema(db_id)
    #     table_names = [table.lower() for table in schema['tables']]
    #     column_names = []
    #     for table in schema['columns']:
    #         col_names = [col[0].lower() for col in schema['columns'][table]]
    #         column_names.extend(col_names)

    #     link_mask = []
    #     for token in question_tokens:
    #         if token in table_names:
    #             link_mask.append("TABLE")
    #         elif token in column_names:
    #             link_mask.append("COLUMN")
    #         else:
    #             link_mask.append("O")
    #     return link_mask
    def schema_linking(self, db_id, question_tokens):
        schema = self.schema_parser.get_schema(db_id)
        table_names = [table.lower() for table in schema['tables']]
        column_names = []
        for table in schema['columns']:
            col_names = [col[0].lower() for col in schema['columns'][table]]
            column_names.extend(col_names)
        link_mask = []
        column_phrases = list(schema['columns'].values())
        column_phrases = [col[0].lower() for table in column_phrases for col in table]
        i = 0
        while i < len(question_tokens):
            token = question_tokens[i]
            if token in table_names:
                link_mask.append("TABLE")
                i += 1
            else:
                matched = False
                for j in range(i+1, len(question_tokens) + 1):
                    sub_tokens = ' '.join(question_tokens[i:j])
                    if sub_tokens in column_phrases:
                        link_mask.append("COLUMN")
                        i = j 
                        matched = True
                        break
                if not matched:
                    link_mask.append("O")
                    i += 1

        return link_mask

    def preprocess(self, db_id, question):
        norm_question = self.normalize_question(question)
        tokens = self.tokenize(norm_question)
        lemmas = self.lemmatize_tokens(tokens)
        link_mask = self.schema_linking(db_id, lemmas)
        return tokens, link_mask
    
    def preprocess_inference(self, question, db_schema):

        norm_question = self.normalize_question(question)
        tokens = self.tokenize(norm_question)
        lemmas = self.lemmatize_tokens(tokens)

        table_names = [table.lower() for table in db_schema['tables']]
        column_names = []
        for table in db_schema['columns']:
            col_names = [col[0].lower() for col in db_schema['columns'][table]]
            column_names.extend(col_names)

        processed_tokens = []
        i = 0
        while i < len(lemmas):
            token = lemmas[i]
            if token in table_names:
                processed_tokens.append(f"<table>{token}</table>")
                i += 1
            else:
                matched = False
                for j in range(i+1, len(lemmas) + 1):
                    sub_tokens = ' '.join(lemmas[i:j])
                    if sub_tokens in column_names:
                        processed_tokens.append(f"<column>{sub_tokens}</column>")
                        i = j
                        matched = True
                        break
                if not matched:
                    processed_tokens.append(token)
                    i += 1
                    
        return ' '.join(processed_tokens)