import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
import pickle
from dataloader.text2sql_dataset import Text2SQLDataset, collate_fn
from model.vocab_builder import Vocab
from model.text2sql_model_wrapper import Text2SQLModel
from preprocess.data_loader import DataLoader as SpiderDataLoader
from preprocess.preprocessor import Preprocessor
from preprocess.schema_parser import SchemaParser

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
dataset_path = "data/train_spider.json"
tables_path = "data/tables.json"

schema_parser = SchemaParser(tables_path)
preprocessor = Preprocessor(schema_parser)
data_loader = SpiderDataLoader()

print("Loading and preprocessing data...")
examples = data_loader.prepare_data(dataset_path, preprocessor)

# Build the vocabulary
vocab = Vocab()
for ex in examples:
    vocab.add_sentence(ex['tokens'])  # Add question tokens
    vocab.add_sentence(ex['sql'].split())  # Add SQL tokens
    vocab.add_sentence(ex.get('schema_tokens', []))  # Add schema tokens (tables/columns)

vocab_size = len(vocab)
print(f"Vocab size: {vocab_size}")

# Save the vocabulary
with open("saved_models/vocab.pkl", "wb") as f:
    pickle.dump(vocab, f)

data_pairs = []
for ex in examples:
    schema_tokens = ex.get('schema_tokens', [])
    question_tokens = ex['tokens']
    sql_tokens = ex['sql'].split()
    data_pairs.append((schema_tokens, question_tokens, sql_tokens))

# Create dataset and dataloader
dataset = Text2SQLDataset(data_pairs, vocab)
train_loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)

# Model hyperparameters
embed_size = 256
hidden_size = 512
num_layers = 2

# Initialize the model
model = Text2SQLModel(
    vocab_size=vocab_size,
    embed_size=embed_size,
    hidden_size=hidden_size,
    output_size=vocab_size,
    num_layers=num_layers
).to(device)

# Loss function and optimizer
criterion = nn.CrossEntropyLoss(ignore_index=vocab.token2idx['<pad>'])
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

# Training parameters
num_epochs = 10  # Set to your required number of epochs
best_loss = float('inf')
patience = 5
patience_counter = 0
print("Starting training...")
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    total_correct = 0
    total_tokens = 0
    batch_count = 0

    for batch in train_loader:
        schema_ids, questions, sqls, schema_lengths, q_lengths, sql_lengths = batch
        schema_ids = schema_ids.to(device)
        questions = questions.to(device)
        sqls = sqls.to(device)

        # Combine schema + question into a single encoder input (matches train_model.py's
        # original intent of feeding schema context alongside the question)
        input_seq = torch.cat([schema_ids, questions], dim=1)
        input_lengths = [s + q for s, q in zip(schema_lengths, q_lengths)]

        optimizer.zero_grad()

        outputs = model(input_seq, input_lengths, sqls, sql_lengths)

        loss = 0
        for t in range(1, sqls.size(1)):  # Start from token 1 to exclude <sos>
            loss += criterion(outputs[:, t, :], sqls[:, t])
            predictions = outputs[:, t, :].argmax(dim=1)
            correct = (predictions == sqls[:, t]).sum().item()
            total_correct += correct
            total_tokens += (sqls[:, t] != vocab.token2idx['<pad>']).sum().item()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

        if batch_count % 100 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_count}, Loss: {loss.item()/sqls.size(1):.4f}")
    avg_loss = total_loss / len(train_loader)
    accuracy = total_correct / total_tokens * 100
    print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%")
    scheduler.step(avg_loss)

    if avg_loss < best_loss:
        best_loss = avg_loss
        patience_counter = 0

        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': best_loss,
        }, "saved_models/best_model.pt")
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping triggered")
            break

print("Training complete. Best loss:", best_loss)