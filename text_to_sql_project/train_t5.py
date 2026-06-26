import torch
from torch.utils.data import DataLoader
import torch.optim as optim
import pickle
from dataloader.text2sql_dataset import Text2SQLDataset, collate_fn
from model.vocab_builder import Vocab
from model.t5model import CustomT5Model
from preprocess.data_loader import DataLoader as SpiderDataLoader
from preprocess.preprocessor import Preprocessor
from preprocess.schema_parser import SchemaParser

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

# Data paths
dataset_path = "data/train_spider.json"
tables_path = "data/tables.json"

# Initialize preprocessing components
schema_parser = SchemaParser(tables_path)
preprocessor = Preprocessor(schema_parser)
data_loader = SpiderDataLoader()

# Load and preprocess data
print("Loading and preprocessing data...")
examples = data_loader.prepare_data(dataset_path, preprocessor)

# Build vocabulary
vocab = Vocab()
for ex in examples:
    vocab.add_sentence(ex['tokens'])
    vocab.add_sentence(ex['sql'].split())
    vocab.add_sentence(ex['schema_tokens'])  # ADD: schema tokens to vocab
vocab_size = len(vocab)
print(f"Vocab size: {vocab_size}")

with open("saved_models/vocab.pkl", "wb") as f:
    pickle.dump(vocab, f)

data_pairs = []
for ex in examples:
    schema_tokens = ex['schema_tokens']   
    question_tokens = ex['tokens']
    sql_tokens = ex['sql'].split()
    data_pairs.append((schema_tokens, question_tokens, sql_tokens))

dataset = Text2SQLDataset(data_pairs, vocab)
train_loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)

# Model hyperparameters
embed_size = 256
hidden_size = 512
num_layers = 2

# Initialize model
model = CustomT5Model(
    vocab_size=vocab_size,
    embed_size=embed_size, 
    hidden_size=hidden_size,
    num_layers=num_layers
).to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

num_epochs = 15
best_loss = float('inf')
patience = 5
patience_counter = 0

print("Starting training...")
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    batch_count = 0

    for batch in train_loader:
        schema_ids, questions, sqls, schema_lengths, q_lengths, sql_lengths = batch
        schema_ids = schema_ids.to(device)
        questions = questions.to(device)
        sqls = sqls.to(device)

        optimizer.zero_grad()
        outputs = model(
            input_ids=torch.cat([schema_ids, questions], dim=-1),
            labels=sqls
        )
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

        if batch_count % 100 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_count}, Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}")

    # Learning rate scheduling
    scheduler.step(avg_loss)

    # Early stopping
    if avg_loss < best_loss:
        best_loss = avg_loss
        patience_counter = 0

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': best_loss,
        }, "saved_models/best_t5_model.pt")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered")
            break

print("Training complete. Best loss:", best_loss)