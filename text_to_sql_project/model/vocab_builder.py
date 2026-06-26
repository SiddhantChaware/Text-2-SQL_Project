class Vocab:
    def __init__(self):
        self.token2idx = {'<pad>': 0, '<sos>': 1, '<eos>': 2, '<unk>': 3}
        self.idx2token = {0: '<pad>', 1: '<sos>', 2: '<eos>', 3: '<unk>'}
        self.next_index = 4

    def add_sentence(self, tokens):
        for token in tokens:
            if token not in self.token2idx:
                self.token2idx[token] = self.next_index
                self.idx2token[self.next_index] = token
                self.next_index += 1

    def encode(self, tokens):
        return [self.token2idx.get(token, 3) for token in tokens]
    
    def print_vocab(self):
        print("Token to Index Mapping:")
        for token, idx in self.token2idx.items():
            print(f"{token}: {idx}")

        print("\nIndex to Token Mapping:")
        for idx, token in self.idx2token.items():
            print(f"{idx}: {token}")

    def decode(self, indices):
        return [self.idx2token.get(idx, '<unk>') for idx in indices]

    def __len__(self):
        return len(self.token2idx)