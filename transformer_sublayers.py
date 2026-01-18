import torch
from torch import nn
import torch.nn.functional as F
from transformer_utils import scaled_dot_product_attention,generate_positional_encoding

# Not Needed
class EmbeddingWithPositionalEncoding(nn.Module):
    def __init__(self,max_seq_len,embedding_dim,vocab_size):
        super().__init__()
        self.embedding_layer = nn.Embedding(embedding_dim=embedding_dim,num_embeddings=vocab_size)
        # This puts the tensor in the righ device
        self.register_buffer("pe",generate_positional_encoding(max_seq_len=max_seq_len,embedding_dim=embedding_dim))
    def forward(self,x):
        # Input batch_size,max_seq_len of tokenid
        tokens = self.embedding_layer(x)
        return tokens + self.pe

class MultiHeadSelfAttention(nn.Module):
    def __init__(self,embedding_dim,h):
        super().__init__()
        self.h = h
        self.lp_qkv = nn.Linear(embedding_dim,embedding_dim*3)
        self.lp_o = nn.Linear(embedding_dim,embedding_dim)
        assert embedding_dim % h == 0, "embedding_dim must be divisible by number of heads h"
        self.head_dim = embedding_dim // h

    def forward(self,input : torch.Tensor, mask = None):
        lp = self.lp_qkv(input) # batch_size x max_seq_len x embedding_dim *3 [2 x 2] [ 2 x 6] so we just have to split it rowwise.
        Q,K,V = torch.chunk(lp,3,dim=-1)
        # Q,K,V = torch.tensor_split(lp,(3),dim=-1)
        batch_size, max_seq_len, embedding_dim = Q.shape
        Q = Q.reshape(batch_size,max_seq_len,self.h,embedding_dim // self.h ).permute(0,2,1,3)
        K = K.reshape(batch_size,max_seq_len,self.h,embedding_dim // self.h ).permute(0,2,1,3)
        V = V.reshape(batch_size,max_seq_len,self.h,embedding_dim // self.h ).permute(0,2,1,3)
        attention_score,attention_weights = scaled_dot_product_attention(Q,K,V,mask)
        concat_attention = attention_score.permute(0,2,1,3).reshape(batch_size,max_seq_len,embedding_dim) 
        mhsa_output = self.lp_o(concat_attention)
        return mhsa_output
    
class MultiHeadCrossAttention(nn.Module):
    def __init__(self,embedding_dim,h):
        super().__init__()
        self.h = h
        self.lp_q = nn.Linear(embedding_dim,embedding_dim)
        self.lp_kv = nn.Linear(embedding_dim,embedding_dim*2)
        self.lp_o = nn.Linear(embedding_dim,embedding_dim)
        assert embedding_dim % h == 0, "embedding_dim must be divisible by number of heads"
        self.head_dim = embedding_dim // h

    def forward(self, decoder_input, encoder_input, mask=None):
        # Query comes from decoder input
        # Key and Value comes from encoder_input
        batch_size, max_seq_len, embedding_dim = decoder_input.shape
        Q = self.lp_q(decoder_input)
        Q = Q.reshape(batch_size,max_seq_len,self.h,embedding_dim//self.h).permute(0,2,1,3)
        batch_size, max_seq_len_enc, embedding_dim = encoder_input.shape
        KV = self.lp_kv(encoder_input)
        K,V = torch.chunk(KV,2,dim=-1)
        K = K.reshape(batch_size,max_seq_len_enc,self.h,embedding_dim//self.h).permute(0,2,1,3)
        V = V.reshape(batch_size,max_seq_len_enc,self.h,embedding_dim//self.h).permute(0,2,1,3)
        attention_score,attention_weights = scaled_dot_product_attention(Q,K,V,mask)
        concat_attention = attention_score.permute(0,2,1,3).reshape(batch_size,max_seq_len,embedding_dim)
        mhca_output = self.lp_o(concat_attention)
        return mhca_output
    
class LayerNorm(nn.Module):
    # It is a combination of BatchNorm and Weight Normalization
    def __init__(self,embedding_dim):
        # Input batch_size x max_seq_len x embedding_dim
        # Gamma and beta has the same shape as Ht your hidden size
        # Need to initialise Gamma and Beta with values
        # Gamma and beta are learned to allow flexibility to adjust the output distribution of the previous sublayer to the input distribution of the previous sublayer
        # The multiplicative parameter is initialized to 1
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(embedding_dim,dtype=torch.float32))
        # The additive parameter is initialized to 0
        self.beta = nn.Parameter(torch.zeros(embedding_dim,dtype=torch.float32))
        # Epsilon is to prevent numerical instability during training due to division by 0 or logarithm of 0
        self.eps = 1e-5
    def forward(self,input):
        # Input batch_size x max_seq_len x embedding_dim
        # Need to compute mean and variance
        mean = torch.mean(input,dim=-1,keepdim=True) # dim = -2 cause we want it rowwise
        # std = torch.std(input,dim=-1,keepdim=True) # dim = -2 cause want it rowwise
        var = torch.var(input,dim=-1,keepdim=True, unbiased=False)
        normalised = (input - mean) / (torch.sqrt(var + self.eps))
        output = normalised * self.gamma + self.beta # rescale then 
        return output
    
class PositionWiseFeedForwardNeuralNetwork(nn.Module):
    """
    Input has shape of 
    batch_size x max_seq_len x embedding_dim
    """
    def __init__(self,embedding_dim):
        super().__init__()
        self.linear1 = nn.Linear(embedding_dim,2048)
        self.linear2 = nn.Linear(2048,embedding_dim)
        # self.relu = nn.ReLU()
        # self.dropout = nn.Dropout(p=dropout_prob)
    def forward(self,input):
        ffn1_output = self.linear1(input)
        act_ffn1_output = F.relu(ffn1_output)
        # We can apply the dropout here which is what people usually do but I am going to follow the actual paper implementation
        output = self.linear2(act_ffn1_output)
        return output