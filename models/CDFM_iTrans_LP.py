import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
from layers.RevIN import RevIN
import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import random

plt.rcParams['pdf.fonttype'] = 42

def seed_everything(seed=2021):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything()

class LongPatternSelecor(torch.nn.Module):
    def __init__(self, long_patterns, Q_s, Q_l, channel_size):
        super(LongPatternSelecor, self).__init__()
        self.Q_s = Q_s
        self.Q_l = Q_l
        self.channel_size = channel_size
        self.long_patterns = long_patterns.repeat(1, 1, Q_s).reshape(-1, channel_size)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) 
        selectec_long_patterns = self.long_patterns[gather_index.long()]
        return selectec_long_patterns
    

        return res, moving_mean

class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """
    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x


class series_decomp(nn.Module):
    """
    Series decomposition block
    """
    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean
        

class Model(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.output_attention = configs.output_attention
        self.use_norm = configs.use_norm

        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        self.class_strategy = configs.class_strategy
        # Encoder-only architecture
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)


        if self.use_norm == 0:
            self.revin_layer = RevIN(configs)
       
        self.Linear_Seasonal_ns = nn.Linear(self.seq_len, self.pred_len)
        self.Linear_Trend_ns = nn.Linear(self.seq_len, self.pred_len)
        
        self.Linear_Seasonal_ns.weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))
        self.Linear_Seasonal_ns.bias = nn.Parameter(torch.zeros([self.pred_len]))
        self.Linear_Trend_ns.weight = nn.Parameter((1/self.seq_len)*torch.ones([self.pred_len,self.seq_len]))
        self.Linear_Trend_ns.bias = nn.Parameter(torch.zeros([self.pred_len]))
        
        self.Linear_Sigma_tpred = nn.Linear(self.seq_len+1, 1)
        self.Linear_Sigma_tpred.weight = nn.Parameter((1/(self.seq_len+1))*torch.ones([1,self.seq_len+1]))

        self.gamma = nn.Parameter(torch.zeros(self.enc_in))
        self.decomp_module = series_decomp(configs.kernel_size)
        self.alpha = configs.alpha
        self.pre_epochs = configs.pre_epochs

        self.x_mark_enc = configs.x_mark_enc
        self.G = configs.G
        
        self.Q_s = configs.Q_s
        self.Q_l = configs.Q_l

        self.channel_mask = configs.channel_mask
        self.long_patterns = configs.long_patterns

        self.long_patterns_selector = LongPatternSelecor(long_patterns=self.long_patterns, Q_s=self.Q_s, Q_l=self.Q_l, channel_size=self.enc_in)


    def forecast(self, x_enc, is_shifted, x_mark_enc, index):
    
        x = x_enc
        removed_long_patterns = self.long_patterns_selector(index, self.seq_len)
        mean = torch.mean(removed_long_patterns, dim=1, keepdim=True)
        removed_long_patterns = self.channel_mask * (removed_long_patterns - mean)
        x_enc = x_enc - removed_long_patterns 

        
        b,l,n = x.shape
        # RevIN 0 Dish-TS 1 FAN 2 SIN 3 SAN 4
        # Normalization from Non-stationary Transformer
        means = x_enc.mean(1, keepdim=True).detach()
        x_enc = x_enc - means
        stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x_enc /= stdev
        # x_enc = self.revin_layer(x_enc, 'norm')
     
        

        _, _, N = x_enc.shape # B L N
        # B: batch_size;    E: d_model; 
        # L: seq_len;       S: pred_len;
        # N: number of variate (tokens), can also includes covariates

        # Embedding
        # B L N -> B N E                (B L N -> B L E in the vanilla Transformer)
        enc_out = self.enc_embedding(x_enc, x_mark_enc) # covariates (e.g timestamp) can be also embedded as tokens
        
        # B N E -> B N E                (B L E -> B L E in the vanilla Transformer)
        # the dimensions of embedded time series has been inverted, and then processed by native attn, layernorm and ffn modules
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # B N E -> B N S -> B S N 
        dec_out = self.projector(enc_out).permute(0, 2, 1)[:, :, :N] # filter the covariates


        restored_long_patterns = self.long_patterns_selector(index + self.seq_len, self.pred_len)
        restored_long_patterns = self.channel_mask * (restored_long_patterns - mean)
        dec_out = dec_out + restored_long_patterns 
    
        # De-Normalization from Non-stationary Transformer
        dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        # dec_out = self.revin_layer(dec_out, 'denorm')

       
        out_s = dec_out

        
        #removed_long_patterns = self.channel_mask * removed_long_patterns
        #x = x - removed_long_patterns

        seasonal_init, trend_init = self.decomp_module(x)
        seasonal_init, trend_init = seasonal_init.permute(0, 2, 1), trend_init.permute(0, 2, 1)
        seasonal_output = self.Linear_Seasonal_ns(seasonal_init)
        trend_output = self.Linear_Seasonal_ns(trend_init)
        out_ns = seasonal_output + trend_output
        out_ns = out_ns.permute(0, 2, 1)

        #restored_long_patterns = self.channel_mask * restored_long_patterns
        #out_ns = out_ns + restored_long_patterns
        
        # calculate the fusion weights 
        sigma_t = torch.std(x, dim=1)
        local_input = torch.cat([sigma_t.unsqueeze(1), x], dim=1)
        sigma_tpred = self.Linear_Sigma_tpred(local_input.permute(0, 2, 1)).squeeze(2)  
        gamma = self.gamma.repeat(b, 1)   
        W = gamma* (sigma_t + sigma_tpred)
        W = W.unsqueeze(1).repeat(1, self.pred_len, 1)   

        # fuse predictions 
        if self.pre_epochs == 0:
            is_shifted = torch.zeros((self.enc_in), dtype=torch.bool)
        
        top_k_chs= self.G.topk(int(self.G.shape[0]*self.alpha)).indices
        nonshifted_chs = torch.nonzero(~is_shifted).squeeze()
        common_mask = torch.isin(top_k_chs, nonshifted_chs)
        sel_chs = top_k_chs[common_mask]

        sel_chs = torch.tensor(sel_chs).to(x.device)
        O = torch.ones_like(W).to(W.device)
        mask = torch.zeros([n]).to(x.device)
        mask = torch.scatter(mask, 0, sel_chs, 1) 
        mask = mask.unsqueeze(0).unsqueeze(0).repeat(b, self.pred_len, 1)   
        W = W * mask
        dec_out = W * out_ns + (O - W) * out_s
        

        return dec_out, out_ns, out_s


    def forward(self, x_enc, is_shifted, x_mark_enc, index):
        dec_out, out_ns, out_s = self.forecast(x_enc, is_shifted, x_mark_enc, index)
        return dec_out[:, -self.pred_len:, :], out_ns, out_s  # [B, L, D]