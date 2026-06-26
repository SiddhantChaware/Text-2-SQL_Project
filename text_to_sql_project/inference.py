import torch
import pickle
from model.vocab_builder import Vocab
from model.text2sql_model_wrapper import Text2SQLModel
from preprocess.preprocessor import Preprocessor
from preprocess.schema_parser import SchemaParser

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open("saved_models/vocab_encdec.pkl", "rb") as f:
    vocab = pickle.load(f)

schema_parser = SchemaParser("data/tables.json")
preprocessor = Preprocessor(schema_parser)

checkpoint = torch.load("saved_models/best_model.pt", map_location=device)
model = Text2SQLModel(
    vocab_size=len(vocab),
    embed_size=256,
    hidden_size=512,
    output_size=len(vocab),
    num_layers=2
).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()


def _generate_schema_tokens(db_id):
    """Mirrors preprocess/data_loader.py's _generate_schema_tokens, so inference
    builds schema tokens the exact same way training did."""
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


def infer_sql(nl_question, db_id):
    # Match training: lemmatized question tokens, prefixed with schema tokens
    question_tokens, _link_mask = preprocessor.preprocess(db_id, nl_question)
    schema_tokens = _generate_schema_tokens(db_id)
    combined_tokens = schema_tokens + question_tokens

    token_indices = [vocab.token2idx.get(token, vocab.token2idx['<unk>']) for token in combined_tokens]
    question_tensor = torch.tensor([token_indices], dtype=torch.long).to(device)

    with torch.no_grad():
        encoder_outputs, encoder_hidden = model.encoder(question_tensor)
        decoder_hidden = encoder_hidden[:1] + encoder_hidden[1:]
        decoder_input = torch.tensor([vocab.token2idx['<sos>']], dtype=torch.long).to(device)

        generated_indices = []
        max_output_len = 50  # adjustable

        for _ in range(max_output_len):
            output, decoder_hidden = model.decoder(
                decoder_input, decoder_hidden, encoder_outputs, model.attention
            )
            top1 = output.argmax(1)
            predicted_idx = top1.item()

            if predicted_idx == vocab.token2idx['<eos>']:
                break

            generated_indices.append(predicted_idx)
            decoder_input = top1  # next input is current prediction

    predicted_tokens = [vocab.idx2token[idx] for idx in generated_indices]
    predicted_sql = ' '.join(predicted_tokens)
    return predicted_sql


print("Text-to-SQL Inference Console (Encoder-Decoder model) \nType 'quit' to exit\n")
print("Available databases:", schema_parser.list_databases())

while True:
    db_id = input("\nEnter database name: ")
    if db_id.lower() == 'quit':
        break
    if db_id not in schema_parser.list_databases():
        print("Invalid database name. Please choose from available databases.")
        continue

    nl_question = input("Enter natural language question: ")
    if nl_question.lower() == 'quit':
        break

    predicted_sql = infer_sql(nl_question, db_id)
    print("Predicted SQL:", predicted_sql)