import torch
import torch.nn as nn
import math

#ENCODER PART
# encoder Input embedding -> (tokens into dense numerical vectors)
class InputEmbedding(nn.Module):
    #d_model is the dimensionality of the vector representation of each token inside the Transformer
    def __init__(self, d_model, vocab_len):
        super().__init__()
        self.d_model = d_model
        self.vocab_len = vocab_len
        self.embedding = nn.Embedding(vocab_len, d_model)

    #3.4 (Embedding & softmax) -> in the embedding layers me multiply those weights by root(d_model)
    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)

#Postion encoding tells about the order sentence are used (man eats fish vs fish eat man)
#only computed once and used during training and inference
#torch.arrange(start,end,dtype,step)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model,seq_len, dropout):
        super().__init__()
        #nn.Dropout randomly zeroing some activations during training with probability p
        self.dropout = nn.Dropout(dropout)
        self.d_model = d_model
        self.seq_len = seq_len

        # Matrix for positional encoding table of (len,d_model)
        pe = torch.zeros(seq_len, d_model)
        #create a vector of shape(len,1)
        #float used here as forward we will use sin and cos (works on float only)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)# add an extra dimension
        #check paper for better reference(3.5 Positional Encoding)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        #sin will be used for even position and cos for odd so that
        #the model can learn relative distances using linear layers
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0) #(1,len,d_model)

        #this way tensor will save in the file along with the state of the model
        self.register_buffer('pe', pe)

    def forward(self, x):
        #requires_grad_ to tell the model that these are not learned during training process
        x = x + self.pe[:, :x.size(1),:].requires_grad_(False)
        return self.dropout(x)

#working with x̂j = alpha *(xj − μj) / (root(σj² + ε)) + beta(Layer Normalization)
#all this to introduce some fluctuation in the data as all b/w 0 and 1 me cause some problem
class LayerNormalization(nn.Module):
    def __init__(self, d_model, eps=1e-12):
        super().__init__()
        self.eps = eps
        # .Parameter makes the parameter learnable
        self.alpha = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.alpha * (x - mean) / torch.sqrt(var + self.eps) + self.bias

# nn.Linear(in_dim, out_dim)
# its saying:
# in_dim → how long x is
# out_dim → how many wᵀx + b you want
class FeedForward(nn.Module):
    #context as per paper d_model dim = 512 and d_ff dim = 2048
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)#W1 and B1
        self.linear_2 = nn.Linear(d_ff, d_model)#W2 and B2
        self.dropout = nn.Dropout(p=dropout)#regularization

    def forward(self, x):
        #(Batch,seq_len,d_model) -> (Batch,seq_len,d_ff) -> (Batch,seq_len,d_model)
        #model has used relu but we can use gelu as per new
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        assert d_model % num_heads == 0,"d_model must be divisible by num_heads"
        self.attention_score = None
        self.d_k = d_model // num_heads
        #to make it of same dimension as input
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)


    @staticmethod
    def attention(query, key, value, mask, dropout=None):
        d_k = query.shape[-1]

        #(batch,seq_len,d_k) ==> (batch,h,seq_len,seq_len)
        attention_score = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            attention_score = attention_score.masked_fill(mask == 0, -1e9)
        attention_score = attention_score.softmax( dim=-1)
        if dropout is not None:
            attention_score = dropout(attention_score)

        return torch.matmul(attention_score, value), attention_score

    def forward(self, q, k, v, mask=None):
        # (Batch,seq_length,d_model) for all query ,key and value
        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        #that split part into 4 vectors
        query = query.view(
            query.shape[0], #Batch
            query.shape[1], #Sequence_length
            self.num_heads, #head
            self.d_k #dk
        ).transpose(1, 2)

        key = key.view(
            key.shape[0],  # Batch
            key.shape[1],  # Sequence_length
            self.num_heads,  # head
            self.d_k  # dk
        ).transpose(1, 2)

        value = value.view(
            value.shape[0],  # Batch
            value.shape[1],  # Sequence_length
            self.num_heads,  # head
            self.d_k  # dk
        ).transpose(1, 2)

        x,self.attention_score = MultiHeadAttention.attention(query, key, value,mask, self.dropout)
        # (Batch,h,seq_len,d_k) --> (Batch,Seq_len,h,d_k) --> (Batch,seq_len,d_model)
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1,self.num_heads * self.d_k)
        #(Batch,seq_len,d_model) --> (Batch,Seq_len,d_model)
        return self.w_o(x)

class ResidualConnection(nn.Module):
    # Add & Norm (Pre-LN)
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.norm = LayerNormalization(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))

class EncoderBlock(nn.Module):
    def __init__(self,self_attention_block : MultiHeadAttention, feed_forward : FeedForward, dropout=0.1):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward = feed_forward
        self.residual_connection = nn.ModuleList(
            [ResidualConnection(self_attention_block.d_model, dropout) for _ in range(2)]
        )

    def forward(self, x, src_mask):
        x = self.residual_connection[0](x,lambda x : self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connection[1](x,self.feed_forward)
        return x

class Encoder(nn.Module):
    def __init__(self, d_model, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(d_model)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class DecoderBlock(nn.Module):
    def __init__(self,self_attention_block : MultiHeadAttention, cross_attention_block : MultiHeadAttention, feed_forward : FeedForward, dropout=0.1):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.cross_attention_block = cross_attention_block
        self.feed_forward = feed_forward
        self.residual_connection = nn.ModuleList(
            [ResidualConnection(self_attention_block.d_model, dropout) for _ in range(3)]
        )

    def forward(self, x, encoder_output,src_mask,tgt_mask):
        x = self.residual_connection[0](x,lambda x : self.self_attention_block(x, x, x, tgt_mask))
        x = self.residual_connection[1](x,lambda x : self.cross_attention_block(x, encoder_output, encoder_output, src_mask))
        x = self.residual_connection[2](x, self.feed_forward)
        return x

class Decoder(nn.Module):
    def __init__(self, d_model, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(d_model)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)

class ProjectionLayer(nn.Module):
    def __init__(self, d_model , vocab_size ):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        return self.proj(x)

class Transformer(nn.Module):
    def __init__(self,
                 encoder : Encoder ,
                 decoder : Decoder ,
                 src_embed : InputEmbedding,
                 tgt_embed : InputEmbedding,
                 src_pos : PositionalEncoding,
                 tgt_pos : PositionalEncoding,
                 projection_layer : ProjectionLayer
                 ):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.src_pos = src_pos
        self.tgt_pos = tgt_pos
        self.projection_layer = projection_layer

    def encode(self, src, src_mask):
        src = self.src_embed(src)
        src = self.src_pos(src)
        return self.encoder(src, src_mask)

    def decode(self, encoded_output, src_mask, tgt, tgt_mask):
        tgt = self.tgt_embed(tgt)
        tgt = self.tgt_pos(tgt)
        return self.decoder(tgt, encoded_output, src_mask, tgt_mask)

    def projection(self, x):
        return self.projection_layer(x)

def build_transformer(src_vocab_size,tgt_vocab_size,src_seq_len,tgt_seq_len,d_model=512,n=6,h=8,dropout : float =0.1,d_ff=2048):
    #create embedding layers
    src_embed = InputEmbedding(d_model,src_vocab_size)
    tgt_embed = InputEmbedding(d_model,tgt_vocab_size)

    #create the positional encoding layers
    src_pos = PositionalEncoding(d_model,src_seq_len,dropout)
    tgt_pos = PositionalEncoding(d_model,tgt_seq_len,dropout)

    #create the encoder block
    encoder_blocks = []
    for _ in range(n):
        encoder_self_attention_block = MultiHeadAttention(d_model,h,dropout)
        feed_forward = FeedForward(d_model,d_ff,dropout)
        encoder_blocks.append(EncoderBlock(encoder_self_attention_block,feed_forward,dropout))

    #create the decoder block
    decoder_blocks = []
    for _ in range(n):
        decoder_self_attention_block = MultiHeadAttention(d_model,h,dropout)
        decoder_cross_attention_block = MultiHeadAttention(d_model,h,dropout)
        feed_forward = FeedForward(d_model,d_ff,dropout)
        decoder_blocks.append(DecoderBlock(decoder_self_attention_block,decoder_cross_attention_block,feed_forward,dropout))

    #create the encode and decoder
    encoder = Encoder(d_model, nn.ModuleList(encoder_blocks))
    decoder = Decoder(d_model, nn.ModuleList(decoder_blocks))

    #create the projection layer
    projection_layer = ProjectionLayer(d_model,tgt_vocab_size)

    #create the transformer
    transformer = Transformer(encoder,decoder,src_embed,tgt_embed,src_pos,tgt_pos,projection_layer)

    #Initialize the parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            torch.nn.init.xavier_uniform_(p)

    return transformer

