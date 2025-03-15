import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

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
    

class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len

        self.enc_in = configs.enc_in
        self.Q_s = configs.Q_s
        self.Q_l = configs.Q_l
        self.use_revin = configs.use_revin
        self.channel_mask = configs.channel_mask
        self.long_patterns = configs.long_patterns

        self.long_patterns_selector = LongPatternSelecor(long_patterns=self.long_patterns, Q_s=self.Q_s, Q_l=self.Q_l, channel_size=self.enc_in)
    
        self.Linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x, index):
        # x: [Batch, Input length, Channel]
        removed_long_patterns = self.long_patterns_selector(index, self.seq_len)
        mean = torch.mean(removed_long_patterns, dim=1, keepdim=True)
        removed_long_patterns = self.channel_mask * (removed_long_patterns - mean)
        x = x - removed_long_patterns 

        seq_mean = torch.mean(x, dim=1, keepdim=True)
        seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
        x = (x - seq_mean) / torch.sqrt(seq_var)

        y = self.Linear(x.permute(0,2,1)).permute(0,2,1)

        restored_long_patterns = self.long_patterns_selector(index + self.seq_len, self.pred_len)
        restored_long_patterns = self.channel_mask * (restored_long_patterns - mean)
        y = y + restored_long_patterns 

        y = y * torch.sqrt(seq_var) + seq_mean
        return y # [Batch, Output length, Channel]