import torch
import torch.nn as nn
from model.text2sql_model import Encoder, Attention, Decoder

class Text2SQLModel(nn.Module):
    def __init__(self, vocab_size, embed_size, hidden_size, output_size, num_layers):
        super(Text2SQLModel, self).__init__()
        self.encoder = Encoder(vocab_size, embed_size, hidden_size)
        self.attention = Attention(hidden_size)
        self.decoder = Decoder(output_size, embed_size, hidden_size)

    def forward(self, input_seq, input_lengths, target_seq, target_lengths):
        encoder_outputs, hidden = self.encoder(input_seq)
        decoder_hidden = hidden[:1] + hidden[1:]

        batch_size, target_len = target_seq.shape
        vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, target_len, vocab_size).to(input_seq.device)

        decoder_input = target_seq[:, 0]  # <sos> token

        for t in range(1, target_len):
            output, decoder_hidden = self.decoder(decoder_input, decoder_hidden, encoder_outputs, self.attention)
            outputs[:, t] = output
            decoder_input = target_seq[:, t]  # teacher forcing

        return outputs