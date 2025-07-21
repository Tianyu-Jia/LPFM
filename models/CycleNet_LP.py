import torch
import torch.nn as nn

class RecurrentCycle(torch.nn.Module):
    # Thanks for the contribution of wayhoww.
    # The new implementation uses index arithmetic with modulo to directly gather cyclic data in a single operation,
    # while the original implementation manually rolls and repeats the data through looping.
    # It achieves a significant speed improvement (2x ~ 3x acceleration).
    # See https://github.com/ACAT-SCUT/CycleNet/pull/4 for more details.
    def __init__(self, cycle_len, channel_size):
        super(RecurrentCycle, self).__init__()
        self.cycle_len = cycle_len
        self.channel_size = channel_size
        self.data = torch.nn.Parameter(torch.zeros(cycle_len, channel_size), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.cycle_len    
        # print(gather_index)
        # exit()
        return self.data[gather_index]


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
        self.cycle_len = configs.cycle
        self.model_type = configs.model_type
        self.d_model = configs.d_model
        self.use_revin = configs.use_revin

        self.Q_s = configs.Q_s
        self.Q_l = configs.Q_l
        self.channel_mask = configs.channel_mask
        self.long_patterns = configs.long_patterns

        self.long_patterns_selector = LongPatternSelecor(long_patterns=self.long_patterns, Q_s=self.Q_s, Q_l=self.Q_l, channel_size=self.enc_in)
        

        self.cycleQueue = RecurrentCycle(cycle_len=self.cycle_len, channel_size=self.enc_in)

        assert self.model_type in ['linear', 'mlp']
        if self.model_type == 'linear':
            self.model = nn.Linear(self.seq_len, self.pred_len)
        elif self.model_type == 'mlp':
            self.model = nn.Sequential(
                nn.Linear(self.seq_len, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.pred_len)
            )

    def forward(self, x, index):
        removed_long_patterns = self.long_patterns_selector(index, self.seq_len)
        mean = torch.mean(removed_long_patterns, dim=1, keepdim=True)
        if self.use_revin:
            removed_long_patterns = self.channel_mask * (removed_long_patterns - mean)
        else:
            removed_long_patterns = self.channel_mask * removed_long_patterns
        x = x - removed_long_patterns 

        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        cycle_index = index % self.cycle_len
        x = x - self.cycleQueue(cycle_index, self.seq_len)
        
        y = self.model((x).permute(0, 2, 1)).permute(0, 2, 1)

        cycle_index = (index + self.seq_len) % self.cycle_len
        y = y + self.cycleQueue(cycle_index, self.pred_len)
        
        restored_long_patterns = self.long_patterns_selector(index + self.seq_len, self.pred_len)
        if self.use_revin:
            restored_long_patterns = self.channel_mask * (restored_long_patterns - mean)
        else:
            restored_long_patterns = self.channel_mask * restored_long_patterns
        y = y + restored_long_patterns 
        
        if self.use_revin:
            y = y * torch.sqrt(seq_var) + seq_mean

        return y
