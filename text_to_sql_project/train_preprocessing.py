import json
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

with open('data/train_spider.json', 'r') as f:
    spider_data = json.load(f)

def question_preprocessing(question):
    question = question.lower().strip()
    question = re.sub(r'[^\w\s]', '', question)
    tokens = word_tokenize(question)
    tokens = [word for word in tokens if word not in stopwords.words('english')]
    return " ".join(tokens)

def query_preprocessing(query):
    query = query.strip()
    query = re.sub(r'\s+', ' ', query)
    query = query.upper()
    return query

processed_data = []
for sample in spider_data:
    processed_sample = {
        "db_id": sample["db_id"],
        "original_question": sample["question"],
        "preprocessed_question": question_preprocessing(sample["question"]),
        "original_query": sample["query"],
        "preprocessed_query": query_preprocessing(sample["query"])
    }
    processed_data.append(processed_sample)

with open('processed_spider.json', 'w') as f:
    json.dump(processed_data, f, indent=4)

for sample in processed_data[:5]:
    print("\nDatabase ID:", sample["db_id"])
    print("Original Question:", sample["original_question"])
    print("Preprocessed Question:", sample["preprocessed_question"])
    print("Original SQL Query:", sample["original_query"])
    print("Preprocessed SQL Query:", sample["preprocessed_query"])