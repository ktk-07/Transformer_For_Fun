import torch
from torch import nn
import torch.nn.functional as F
from transformer_sublayers import MultiHeadSelfAttention,MultiHeadCrossAttention,PositionWiseFeedForwardNeuralNetwork,LayerNorm

class EncoderLayer(nn.Module):
    def __init__(self,embedding_dim,h,dropout_prob):
        super().__init__()
        self.mhsa = MultiHeadSelfAttention(embedding_dim=embedding_dim,h=h)
        self.layer_norm1 = LayerNorm(embedding_dim=embedding_dim)
        self.layer_norm2 = LayerNorm(embedding_dim=embedding_dim)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.ffn = PositionWiseFeedForwardNeuralNetwork(embedding_dim=embedding_dim)
    def forward(self,encoder_input,mask=None):
        # Sublayer 1: Multi-Head Self Attention
        mhsa_output = self.mhsa(encoder_input,mask=mask)
        mhsa_output_dropout = self.dropout(mhsa_output)
        final_mhsa_output = self.layer_norm1(mhsa_output_dropout+encoder_input)

        # Sublayer 2: Positionwise FeedFoward NeuralNetwork
        ffn_output = self.ffn(final_mhsa_output)
        ffn_output_dropout = self.dropout(ffn_output)
        final_ffn_output = self.layer_norm2(ffn_output_dropout+final_mhsa_output)
        return final_ffn_output

class DecoderLayer(nn.Module):
    def __init__(self,embedding_dim,h,dropout_prob):
        super().__init__()
        self.mhsa = MultiHeadSelfAttention(embedding_dim=embedding_dim,h=h)
        self.mhca = MultiHeadCrossAttention(embedding_dim=embedding_dim,h=h)
        self.layer_norm1 = LayerNorm(embedding_dim=embedding_dim)
        self.layer_norm2 = LayerNorm(embedding_dim=embedding_dim)
        self.layer_norm3 = LayerNorm(embedding_dim=embedding_dim)
        self.dropout = nn.Dropout(p=dropout_prob)
        self.ffn = PositionWiseFeedForwardNeuralNetwork(embedding_dim=embedding_dim)
    def forward(self,decoder_input,encoder_output,decoder_mask,encoder_decoder_mask):
        # Sublayer 1 : Masked Multi-Head Self Attention
        mhsa_output = self.mhsa(decoder_input,mask=decoder_mask)
        mhsa_output_dropout = self.dropout(mhsa_output)
        final_mhsa_output = self.layer_norm1(mhsa_output_dropout+decoder_input)

        # Sublayer 2 : Multi-Head Cross Attention
        mhca_output = self.mhca(decoder_input=final_mhsa_output,encoder_input=encoder_output,mask=encoder_decoder_mask)
        mhca_output_dropout = self.dropout(mhca_output)
        final_mhca_output = self.layer_norm2(mhca_output_dropout+final_mhsa_output)

        # Sublayer 3 : Positionwise FeedForward Neural Network
        ffn_output = self.ffn(final_mhca_output)
        ffn_output_dropout = self.dropout(ffn_output)
        # final_ffn_output = self.layer_norm3(ffn_output_dropout+final_mhsa_output) this is 1 error i spotted
        final_ffn_output = self.layer_norm3(ffn_output_dropout+final_mhca_output)
        return final_ffn_output