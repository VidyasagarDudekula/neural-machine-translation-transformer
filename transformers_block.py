import torch
import torch.nn as nn
import torch.nn.functional as F
import math

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")



class InputEmbeddings(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embeddings = nn.Embedding(self.vocab_size, self.d_model)
        
    def forward(self, inputs):
        # B, T
        inputs = self.embeddings(inputs) * math.sqrt(self.d_model) # B, T, C
        return inputs


class PositionalEmbeddings(nn.Module):
    def __init__(self, seq_len: int, d_model: int):
        super().__init__()
        self.seq_len = seq_len
        self.d_model = d_model
        pe = torch.zeros((self.seq_len, self.d_model), dtype=torch.float)
        temp = torch.arange(self.seq_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000)/d_model))
        pe[:, ::2] = torch.sin(temp*div)
        pe[:, 1::2] = torch.cos(temp*div)
        self.register_buffer('pos_embed', pe)
    
    def forward(self, inputs):
        # B, T, C
        B, T, C = inputs.shape
        inputs = inputs + self.pos_embed[:T, :].requires_grad_(False)
        return inputs


class LayerNormalization(nn.Module):
    def __init__(self, d_model: int, eps: float=1e-6):
        super().__init__()
        self.weights = nn.Parameter(torch.ones((d_model)))
        self.biases = nn.Parameter(torch.zeros(d_model))
        self.eps = eps
    
    def forward(self, inputs):
        mean = torch.mean(inputs, dim=-1, keepdim=True)
        var = torch.var(inputs, dim=-1, keepdim=True)
        out = self.weights * ((inputs - mean)/(torch.sqrt(var + self.eps))) + self.biases
        return out


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int, seq_len: int, num_heads: int, is_decoder: bool, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.seq_len = seq_len
        self.is_decoder = is_decoder
        self.dropout = dropout
        assert d_model%num_heads == 0
        self.num_heads = num_heads
        self.head_size = self.d_model//self.num_heads
        self.wq = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_model, self.d_model, bias=False)
        self.wo = nn.Linear(self.d_model, self.d_model)
        self.dp1 = nn.Dropout(self.dropout)
        self.register_buffer('tril', torch.tril(torch.ones(self.seq_len, self.seq_len)).bool())
        self.dp2 = nn.Dropout(self.dropout)
    
    def forward(self, inputs, mask = None):
        B, T, C = inputs.shape
        q = self.wq(inputs).reshape(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = self.wk(inputs).reshape(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = self.wv(inputs).reshape(B, T, self.num_heads, self.head_size).transpose(1, 2)
        qk = (q @ k.transpose(-2, -1))/math.sqrt(self.head_size)
        if self.is_decoder:
            qk = qk.masked_fill(~self.tril[:T, :T], value=float("-inf"))
        if mask is not None:
            if mask.dim()==2:
                mask = mask.unsqueeze(0).unsqueeze(1)
            qk = qk.masked_fill(~mask, value=float("-inf"))
        attns = F.softmax(qk, dim=-1)
        attns = attns @ v
        attns = attns.transpose(1, 2).reshape(B, T, C)
        attns = self.wo(attns)
        return self.dp2(attns)


class CrossAttentionBlock(SelfAttentionBlock):
    def forward(self, inputs, encoder_output, mask=None):
        Bq, Tq, Cq = inputs.shape
        Bk, Tk, Ck = encoder_output.shape
        Bv, Tv, Cv = encoder_output.shape
        q = self.wq(inputs).reshape(Bq, Tq, self.num_heads, self.head_size).transpose(1, 2)
        k = self.wk(encoder_output).reshape(Bk, Tk, self.num_heads, self.head_size).transpose(1, 2)
        v = self.wv(encoder_output).reshape(Bv, Tv, self.num_heads, self.head_size).transpose(1, 2)
        qk = (q @ k.transpose(-2, -1))/math.sqrt(self.head_size)
        if mask is not None:
            if mask.dim()==2:
                mask = mask.unsqueeze(0).unsqueeze(1)
            qk = qk.masked_fill(~mask, value=float("-inf"))
        attns = F.softmax(qk, dim=-1)
        attns = attns @ v
        attns = attns.transpose(1, 2).reshape(Bq, Tq, Cq)
        attns = self.wo(attns)
        return self.dp2(attns)


class ResidualNetwork(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()
        self.dp = nn.Dropout(dropout)

        
    def forward(self, inputs, prev_layer):
        inputs = inputs + prev_layer
        inputs = self.dp(inputs)
        return inputs
    
class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.network = nn.Sequential(
            nn.Linear(d_model, d_model*4),
            nn.ReLU(),
            nn.Linear(d_model*4, d_model)
        )
        self.dp = nn.Dropout(dropout)
        
    def forward(self, inputs):
        inputs = self.network(inputs)
        inputs = self.dp(inputs)
        return inputs


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, self_attention_block: SelfAttentionBlock, feed_forward_network: FeedForwardNetwork, dropout: float):
        super().__init__()
        self.self_atten = self_attention_block
        self.ff_net = feed_forward_network
        self.residual_nets = nn.ModuleList([ResidualNetwork(dropout) for _ in range(2)])
        self.norm1 = LayerNormalization(d_model)
        self.norm2 = LayerNormalization(d_model)
    
    def forward(self, inputs, src_mask):
        norm_out = self.norm1(inputs)
        inputs = self.residual_nets[0](inputs, self.self_atten(norm_out, src_mask))
        norm_out = self.norm2(inputs)
        inputs = self.residual_nets[1](inputs, self.ff_net(norm_out))
        return inputs


class Encoder(nn.Module):
    def __init__(self, layers: nn.ModuleList, dropout: float):
        super().__init__()
        self.layers = layers
        self.dp = nn.Dropout(dropout)
    
    def forward(self, inputs, src_mask):
        for layer in self.layers:
            inputs = layer(inputs, src_mask)
        return self.dp(inputs)


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, self_attention_block: SelfAttentionBlock, cross_attention_block: CrossAttentionBlock, feed_forward_network: FeedForwardNetwork, dropout: float):
        super().__init__()
        self.self_attn = self_attention_block
        self.cross_attn = cross_attention_block
        self.ff_nets = feed_forward_network
        self.dropout = dropout
        self.norm1 = LayerNormalization(d_model)
        self.norm2 = LayerNormalization(d_model)
        self.norm3 = LayerNormalization(d_model)
        self.res_nets = nn.ModuleList([ResidualNetwork(dropout) for _ in range(3)])
    
    def forward(self, inputs, encoder_output, src_mask, tgt_mask):
        inputs = self.res_nets[0](inputs, self.self_attn(self.norm1(inputs), tgt_mask))
        inputs = self.res_nets[1](inputs, self.cross_attn(self.norm2(inputs), encoder_output, src_mask))
        inputs = self.res_nets[2](inputs, self.ff_nets(self.norm3(inputs)))
        return inputs


class Decoder(nn.Module):
    def __init__(self, layers: nn.ModuleList, dropout: float):
        super().__init__()
        self.layers = layers
        self.dp = nn.Dropout(dropout)
    
    def forward(self, inputs, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            inputs = layer(inputs, encoder_output, src_mask, tgt_mask)
        return self.dp(inputs)


class ProjectionLayer(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.layer = nn.Linear(d_model, vocab_size)
    
    def forward(self, inputs):
        inputs = self.layer(inputs)
        return inputs


class Transformers(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, src_input_embed: InputEmbeddings, src_pos_embed: PositionalEmbeddings, tgt_input_embed: InputEmbeddings, tgt_pos_embed: PositionalEmbeddings, proj_layer: ProjectionLayer):
        super().__init__()
        self.src_input_embed = src_input_embed
        self.src_pos_embed = src_pos_embed
        self.tgt_input_embed = tgt_input_embed
        self.tgt_pos_embed = tgt_pos_embed
        self.encoder_block = encoder
        self.decoder_block = decoder
        self.proj_layer = proj_layer
    
    def encode(self, inputs, src_mask):
        inputs = self.src_input_embed(inputs)
        inputs = self.src_pos_embed(inputs)
        inputs = self.encoder_block(inputs, src_mask)
        return inputs
    
    def decode(self, inputs, encoder_output, src_mask, tgt_mask):
        inputs = self.tgt_input_embed(inputs)
        inputs = self.tgt_pos_embed(inputs)
        inputs = self.decoder_block(inputs, encoder_output, src_mask, tgt_mask)
        return inputs
    
    def projection(self, inputs):
        inputs = self.proj_layer(inputs)
        return inputs


def build_transformers(src_vocab_size: int, tgt_vocab_size: int, d_model: int, src_seq_len: int, tgt_seq_len: int, num_heads: int, N: int):
    src_input_embed = InputEmbeddings(src_vocab_size, d_model)
    src_pos_embed = PositionalEmbeddings(src_seq_len, d_model)
    
    tgt_input_embed = InputEmbeddings(tgt_vocab_size, d_model)
    tgt_pos_embed = PositionalEmbeddings(tgt_seq_len, d_model)
    
    proj_layer = ProjectionLayer(d_model, tgt_vocab_size)
    
    encoder_blocks = []
    for _ in range(N):
        self_attn = SelfAttentionBlock(d_model, src_seq_len, num_heads, False, 0.1)
        ff_net = FeedForwardNetwork(d_model, 0.1)
        encoder_block = EncoderBlock(d_model=d_model, self_attention_block=self_attn, feed_forward_network=ff_net, dropout=0.1)
        encoder_blocks.append(encoder_block)
    encoder_blocks = nn.ModuleList(encoder_blocks)
    
    encoder = Encoder(encoder_blocks, 0.1)
    
    decoder_blocks = []
    for _ in range(N):
        self_attn = SelfAttentionBlock(d_model, tgt_seq_len, num_heads, True, 0.1)
        cross_attn = CrossAttentionBlock(d_model, tgt_seq_len, num_heads, False, 0.1)
        ff_net = FeedForwardNetwork(d_model, 0.1)
        decoder_block = DecoderBlock(d_model=d_model, self_attention_block=self_attn, cross_attention_block=cross_attn, feed_forward_network=ff_net, dropout=0.1)
        decoder_blocks.append(decoder_block)
    decoder_blocks = nn.ModuleList(decoder_blocks)
    
    decoder = Decoder(decoder_blocks, 0.1)
    
    transformer = Transformers(encoder=encoder, decoder=decoder, src_input_embed=src_input_embed, src_pos_embed=src_pos_embed, tgt_input_embed=tgt_input_embed, tgt_pos_embed=tgt_pos_embed, proj_layer=proj_layer)
    
    for p in transformer.parameters():
        if p.dim()>1:
            nn.init.xavier_uniform_(p)
    
    return transformer
    
    
    
    

    

if __name__ == '__main__':
    # ca = CrossAttentionBlock(d_model=512, seq_len=256, num_heads=4, is_decoder=False, dropout=0.2)
    in_emb = PositionalEmbeddings(256, 512)
    in_emb = in_emb.to(device=device)
    x = torch.randn((3, 256, 512), device=device)
    # y = torch.randn((1, 246, 512))
    # out = ca(x, y)
    out = in_emb(x)
    print(out.shape)
    
