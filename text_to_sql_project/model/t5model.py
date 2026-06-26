import torch
import torch.nn as nn
from transformers import T5ForConditionalGeneration, T5Config

class CustomT5Model(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, num_layers=2):
        super(CustomT5Model, self).__init__()
        self.config = T5Config(
            vocab_size=vocab_size,
            d_model=embed_size,
            d_ff=hidden_size,
            num_layers=num_layers,
            num_decoder_layers=num_layers,
            num_heads=8,
            dropout_rate=0.1,
            pad_token_id=0,
            decoder_start_token_id=0
        )
        self.t5_model = T5ForConditionalGeneration(self.config)

    def forward(self, input_ids, attention_mask=None, labels=None):
        if attention_mask is None:
            attention_mask = (input_ids != 0).long()

        outputs = self.t5_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )

        return outputs

    def generate_sql(self, question_input_ids, schema_input_ids=None, attention_mask=None, max_length=50):
        if schema_input_ids is not None:
            combined_input_ids = torch.cat([schema_input_ids, question_input_ids], dim=-1)
        else:
            combined_input_ids = question_input_ids

        if attention_mask is None:
            attention_mask = (combined_input_ids != 0).long()

        generated_ids = self.t5_model.generate(
            input_ids=combined_input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=4,
            early_stopping=True,
            pad_token_id=0,
            eos_token_id=2  # Assuming <eos> token id is 2
        )

        return generated_ids