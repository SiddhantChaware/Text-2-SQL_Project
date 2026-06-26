import torch
from torch.utils.data import Dataset

class Text2SQLDataset(Dataset):
    def __init__(self, data, vocab):
        self.data = data 
        self.vocab = vocab

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        schema_tokens, question_tokens, sql_tokens = self.data[idx]

        schema_indices = self.vocab.encode(schema_tokens)
        question_indices = self.vocab.encode(question_tokens)
        sql_indices = [self.vocab.token2idx['<sos>']] + \
                      self.vocab.encode(sql_tokens) + \
                      [self.vocab.token2idx['<eos>']]

        return (
            torch.tensor(schema_indices, dtype=torch.long),
            torch.tensor(question_indices, dtype=torch.long),
            torch.tensor(sql_indices, dtype=torch.long)
        )

def collate_fn(batch):
    schema_ids, question_ids, sql_ids = zip(*batch)

    schema_lengths = [len(s) for s in schema_ids]
    question_lengths = [len(q) for q in question_ids]
    sql_lengths = [len(s) for s in sql_ids]

    schema_padded = torch.nn.utils.rnn.pad_sequence(schema_ids, batch_first=True, padding_value=0)
    question_padded = torch.nn.utils.rnn.pad_sequence(question_ids, batch_first=True, padding_value=0)
    sql_padded = torch.nn.utils.rnn.pad_sequence(sql_ids, batch_first=True, padding_value=0)

    return (
        schema_padded, question_padded, sql_padded,
        schema_lengths, question_lengths, sql_lengths
    )