import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from typing_extensions import Union,Optional
import math


# This function has some error and is numericallly instable
# We use direct division for numerical stability
# I tested the output it seems to be the same

# def generate_positional_encoding(max_seq_len,embedding_dim):
#     sent = torch.arange(embedding_dim).unsqueeze(0).repeat(max_seq_len,1)
#     pos = torch.arange(max_seq_len).unsqueeze(1)
#     even = sent[:,::2]
#     actual_even = torch.sin(pos / (10000 ** (even / embedding_dim)))
#     actual_odd = torch.cos(pos / (10000 ** (even / embedding_dim)))
#     actual = torch.zeros(max_seq_len,embedding_dim)
#     actual[:,::2] = actual_even
#     actual[:,1::2] = actual_odd
#     return actual.unsqueeze(0)

def generate_positional_encoding(max_seq_len, embedding_dim):
    position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)  # (max_seq_len, 1)
    div_term = torch.exp(torch.arange(0, embedding_dim, 2).float() * (-math.log(10000.0) / embedding_dim))  # (embedding_dim/2)

    pe = torch.zeros(max_seq_len, embedding_dim)
    pe[:, 0::2] = torch.sin(position * div_term)  # even indices
    pe[:, 1::2] = torch.cos(position * div_term)  # odd indices
    return pe.unsqueeze(0)  # shape (1, max_seq_len, embedding_dim)


# # Wrong way of masking
# def create_mask(batch_size,seq_len,max_seq_len, withlookahead = True):
#     # input is for q * k is 
#     # q => (batch_size x head x max_seq_len x max_seq_len) k => (batch_size x head x max_seq_len x max_seq_len)
#     # q@k.T = batch_size x head x max_seq_len x max_seq_len
#     # for head dimension putting a 1 is find due to broadcasting.
#     if max_seq_len == seq_len:
#         padding_mask = torch.ones(batch_size,1,seq_len,seq_len,dtype=torch.long)
#     else:
#         # For padding_mask we just have to pad 
#         padding_mask = torch.ones(batch_size,1,max_seq_len,max_seq_len,dtype=torch.long)
#         # Direct indexing is faster thaan concatenation
#         padding_mask[:,:,seq_len:,:] = 0
#     if not withlookahead:
#         return padding_mask
#     lookahead_mask = torch.tril(torch.ones(batch_size,1,max_seq_len,max_seq_len,dtype=torch.long))
#     # print(padding_mask)
#     # print(lookahead_mask)
#     mask = lookahead_mask & padding_mask
#     return mask

def create_padding_mask(src_input_ids, padding_id):
    # Used for both encoder
    # The src_input_ids for both encoder
    # We are masking the source tokens only, query from decoder, k and value from encoder
    # Input Batch_size x src_seq_len
    # Output Batch_size x 1 x 1 x src_seq_len for encoder/decoder
    return (src_input_ids != padding_id).unsqueeze(1).unsqueeze(2).to(src_input_ids.device)

def create_padding_mask_decoder(src_input_ids, src_padding_id, tgt_input_ids, tgt_padding_id):
    # Used for both encoder and decoder
    # The src_input_ids for both encoder and decoder from from the encoder
    # In the decoder, attention weights tgt_seq_len (query from decoder) x src_seq_len (key,value from encoder) 
    # We are masking the source tokens only, query from decoder, k and value from encoder
    # Input Batch_size x src_seq_len and Batch_size x tgt_seq_len
    # Output Batch_size x 1 x tgt_seq_len x src_seq_len for encoder/decoder
    src_mask = create_padding_mask(src_input_ids=src_input_ids,padding_id=src_padding_id)
    tgt_mask = (tgt_input_ids != tgt_padding_id).unsqueeze(1).unsqueeze(3).to(tgt_input_ids.device) # original is batch_size x tgt_len => batch_size x 1 x tgt_len x 1
    return tgt_mask & src_mask

def create_casual_mask(tgt_max_len):
    # Only tgt is needed because it is used in decoder only
    # Output => 1 x 1 x tgt_max_len x tgt_max_len
    return torch.tril(torch.ones(tgt_max_len,tgt_max_len,dtype=torch.long)).unsqueeze(0).unsqueeze(0).to(tgt_max_len.device)

def create_combined_mask(tgt_input_ids, padding_id, tgt_max_len):
    # Masked Multi Head Self Attention in Decoder Uses this
    # Output => Batch_size x 1 x tgt_max_len x src_max_len
    padding_mask = create_padding_mask(src_input_ids=tgt_input_ids,padding_id=padding_id)
    casual_mask = create_casual_mask(tgt_max_len=tgt_max_len)
    return padding_mask & casual_mask

# Only during the forward pass then we split into the different heads
def scaled_dot_product_attention(Q : torch.tensor,K: torch.tensor,V : torch.tensor, mask=None) -> Union[torch.Tensor, torch.Tensor]:
    # We dont split it inside here 
    # Input Q,K,V: batch_size x h x max_seq_len x (embedding_dim/h) 
    # Output the attention_score and the attention_weights
    # attention_weights = batch_size x h x max_seq_len x max_seq_len
    # Attention Score = batch_size x h x max_seq_len x (embedding_dim/h) (Should be the same)
    # Input batch_size x max_seq_len x embedding_dim
    # Need to consider the mask, we just assume that there is a padding and lookahead mask combined already
    # In the encoder, no mask. In the decoder there is always a mask
    (batch_size, h, max_seq_len,embedding_dim) = Q.shape
    attention_weights = (Q @ K.transpose(-2,-1)) / math.sqrt(embedding_dim)
    if mask is not None:
        # Do we want to precompute the mask or compute the mask within the scaled dot product attention
        # so it should be a lower triangle mask
        # .masked_fill fills the area where values = 1 with the values
        # we put a small value to prevent numerical instability cause by logarithm of 0 or division by 0
        attention_weights = attention_weights.masked_fill(mask == 0 , float("-1e10"))
    # That means softmax over row-wise vectors, i.e., dim = -1.
    # Last dimension (dim=-1) is column index,
    # But softmax is applied across that dimension,
    # So each row gets its own softmax → row-wise softmax.
    # The mental model is: the dimension you specify is the one that gets "collapsed" or "reduced" by the operation. That's why dim=-1 gives you row-wise softmax - you're computing across the columns, leaving each row with its own probability distribution.
    attention_weights = F.softmax(attention_weights , dim=-1) 
    # print('attention weights',attention_weights)
    attention_score = attention_weights @ V
    return (attention_score,attention_weights)