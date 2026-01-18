# Todo tomorrow
# finish up the training
import torch
from torch import nn
import torch.nn.functional as F
from transformer_utils import generate_positional_encoding
from transformer_sublayers import EmbeddingWithPositionalEncoding
from transformer_layers import DecoderLayer,EncoderLayer


# In addition, we apply dropout to the sums of the embeddings and the positional encodings in both the encoder and decoder stacks
class Encoder(nn.Module):
    def __init__(self,embedding_dim,h,dropout_prob,n):
        super().__init__()
        self.encoder = nn.ModuleList([EncoderLayer(embedding_dim=embedding_dim,h=h,dropout_prob=dropout_prob) for _ in range(n)])
    def forward(self,encoder_input,encoder_mask):
        encoder_output = encoder_input
        for layer in self.encoder:
            encoder_output = layer(encoder_input=encoder_output,mask=encoder_mask)
        return encoder_output
    
class Decoder(nn.Module):
    def __init__(self,embedding_dim,h,dropout_prob,n):
        super().__init__()
        self.decoder = nn.ModuleList([DecoderLayer(embedding_dim=embedding_dim,h=h,dropout_prob=dropout_prob) for _ in range(n)])

    def forward(self,decoder_input,encoder_output,decoder_mask,encoder_decoder_mask):
        decoder_output = decoder_input
        for layer in self.decoder:
            decoder_output = layer(decoder_input=decoder_output,encoder_output=encoder_output,decoder_mask=decoder_mask,encoder_decoder_mask=encoder_decoder_mask)   
        return decoder_output

class Transformer(nn.Module):
    def __init__(self,source_vocab_size,target_vocab_size,embedding_dim,num_of_heads,dropout_prob,n,global_max_seq_len,src_padding_idx,tgt_padding_idx):
        super().__init__()
        self.source_embeddings = nn.Embedding(num_embeddings=source_vocab_size,embedding_dim=embedding_dim,padding_idx=src_padding_idx)
        self.target_embeddings = nn.Embedding(num_embeddings=target_vocab_size,embedding_dim=embedding_dim,padding_idx=tgt_padding_idx)
        self.linear = nn.Linear(embedding_dim,target_vocab_size)
        # Precompute the larget buffer, but only use the necessary encoding depending on the src/tgt sequence
        self.register_buffer("pe",generate_positional_encoding(max_seq_len=global_max_seq_len,embedding_dim=embedding_dim))
        self.encoder = Encoder(embedding_dim=embedding_dim,h=num_of_heads,dropout_prob=dropout_prob,n=n)
        self.decoder = Decoder(embedding_dim=embedding_dim,h=num_of_heads,dropout_prob=dropout_prob,n=n)
        self.dropout = nn.Dropout(p=dropout_prob)


    def forward(self,source_input,target_input,src_max_len,tgt_max_len,encoder_mask,decoder_mask,encoder_decoder_mask):
        encoder_input = self.source_embeddings(source_input) + self.pe[:,:src_max_len,:]
        encoder_input = self.dropout(encoder_input)

        decoder_input = self.target_embeddings(target_input) + self.pe[:,:tgt_max_len,:]
        decoder_input = self.dropout(decoder_input)

        encoder_output = self.encoder(encoder_input=encoder_input,encoder_mask=encoder_mask)
        decoder_output = self.decoder(decoder_input=decoder_input,encoder_output=encoder_output,decoder_mask=decoder_mask,encoder_decoder_mask=encoder_decoder_mask)
        output = self.linear(decoder_output)
        return output
        

        