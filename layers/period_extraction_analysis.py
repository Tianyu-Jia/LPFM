from collections import Counter
import numpy as np
import torch
import pywt
from models.DLinear import series_decomp

def FFT_for_Qs(self):
    train_data, train_loader = self._get_data('train')
    val_data, val_loader = self._get_data('val')
    test_data, test_loader = self._get_data('test')
    val_test_len = len(val_data.data_x) + len(test_data.data_x)
    data = train_data.data_x.copy() 
    data = torch.tensor(data).float()
    l, n = data.shape

    Q_s_set = []
    for data in train_loader:
        lookback_window = data[0]
        for i in range(lookback_window.shape[0]):
            true_fft = torch.fft.rfft(lookback_window[i,:,0], dim=0)
            amps = torch.abs(true_fft)
            amps[0] = 0.0
            top_index = torch.argmax(amps)
            if top_index == 0:
                continue
            period = lookback_window.shape[1] // top_index
            Q_s_set.append(period.item())   
    counter = Counter(Q_s_set)
    counter_sorted = sorted(
        counter.items(),
        key=lambda x: x[1],
        reverse=True
    )
    print('\nQ_s frequency:')

    for q, cnt in counter_sorted:
        print(f'Q_s={q}, count={cnt}')



def STFT_for_Qs(self):
    train_data, train_loader = self._get_data('train')
    val_data, val_loader = self._get_data('val')
    test_data, test_loader = self._get_data('test')
    val_test_len = len(val_data.data_x) + len(test_data.data_x)
    data = train_data.data_x.copy() 
    data = torch.tensor(data).float()
    l, n = data.shape

    Q_s_set = []
    for data in train_loader:
        lookback_window = data[0]
        for i in range(lookback_window.shape[0]):
            signal = lookback_window[i, :, 0]
            stft_result = torch.stft(signal, n_fft=24, hop_length=8, return_complex=True)
            amps = torch.abs(stft_result)
            mean_amps = amps.mean(dim=1)
            mean_amps[0] = 0.0
            top_index = torch.argmax(mean_amps)

            if top_index == 0:
                continue
            period = lookback_window.shape[1] / top_index.item()
            Q_s_set.append(int(period))
    counter = Counter(Q_s_set)
    counter_sorted = sorted(
        counter.items(),
        key=lambda x: x[1],
        reverse=True
    )
    print('\nSTFT Q_s frequency:')
    for q, cnt in counter_sorted:
        print(f'Q_s={q}, count={cnt}')

def Wavelets_for_Qs(self):
    train_data, train_loader = self._get_data('train')
    val_data, val_loader = self._get_data('val')
    test_data, test_loader = self._get_data('test')
    val_test_len = len(val_data.data_x) + len(test_data.data_x)
    data = train_data.data_x.copy() 
    data = torch.tensor(data).float()
    l, n = data.shape

    Q_s_set = []
    for data in train_loader:
        lookback_window = data[0]
        for i in range(lookback_window.shape[0]):
            signal = lookback_window[i, :, 0].cpu().numpy()
            seq_len = len(signal)
            scales = np.arange(1, seq_len // 4)
            coeffs, freqs = pywt.cwt(signal, scales, 'morl')
            energy = np.mean(np.abs(coeffs), axis=1)
            periods = 1 / freqs
            best_period = periods[np.argmax(energy)]
            Q_s_set.append(int(best_period))
    counter = Counter(Q_s_set)
    counter_sorted = sorted(
        counter.items(),
        key=lambda x: x[1],
        reverse=True
    )
    print('\nWavelet Q_s frequency:')
    for q, cnt in counter_sorted:
        print(f'Q_s={q}, count={cnt}')



def FFT_for_Ql(self):
    train_data, train_loader = self._get_data('train')
    val_data, val_loader = self._get_data('val')
    test_data, test_loader = self._get_data('test')
    val_test_len = len(val_data.data_x) + len(test_data.data_x)

    data = train_data.data_x.copy() 
    data = torch.tensor(data).float()
    l, n = data.shape

    data = data[:int(data.shape[0]/self.args.Q_s)*self.args.Q_s]
    data = data.reshape(-1, self.args.Q_s, n)
    data = torch.tensor(data).float()
    data = torch.mean(data, dim=1) 

    smoother = series_decomp(25)
    data = data.unsqueeze(0)
    _, data = smoother(data)
    data = data.squeeze(0)

    for i in range(data.shape[1]):
        true_fft = torch.fft.rfft(data[:,i], dim=0)
        amps = torch.abs(true_fft)
        amps[0] = 0.0
        top_index = torch.argmax(amps)
        period = data.shape[0] // top_index
        print(period)


def STFT_for_Ql(self):
    train_data, train_loader = self._get_data('train')
    val_data, val_loader = self._get_data('val')
    test_data, test_loader = self._get_data('test')
    val_test_len = len(val_data.data_x) + len(test_data.data_x)

    data = train_data.data_x.copy() 
    data = torch.tensor(data).float()
    l, n = data.shape

    data = data[:int(data.shape[0]/self.args.Q_s)*self.args.Q_s]
    data = data.reshape(-1, self.args.Q_s, n)
    data = torch.tensor(data).float()
    data = torch.mean(data, dim=1) 

    smoother = series_decomp(25)
    data = data.unsqueeze(0)
    _, data = smoother(data)
    data = data.squeeze(0)

    for i in range(data.shape[1]):
        stft_result = torch.stft(
                data[:,i],
                n_fft=96,
                hop_length=8,
                return_complex=True
            )
        amps = torch.abs(stft_result)
        mean_amps = amps.mean(dim=1)
        mean_amps[0] = 0.0
        top_index = torch.argmax(mean_amps)

        if top_index == 0:
            continue
        period = data.shape[0] // top_index.item()
        print(period)

def Wavelets_for_Ql(self):
    train_data, train_loader = self._get_data('train')
    val_data, val_loader = self._get_data('val')
    test_data, test_loader = self._get_data('test')
    val_test_len = len(val_data.data_x) + len(test_data.data_x)

    data = train_data.data_x.copy() 
    data = torch.tensor(data).float()
    l, n = data.shape

    data = data[:int(data.shape[0]/self.args.Q_s)*self.args.Q_s]
    data = data.reshape(-1, self.args.Q_s, n)
    data = torch.tensor(data).float()
    data = torch.mean(data, dim=1) 

    smoother = series_decomp(25)
    data = data.unsqueeze(0)
    _, data = smoother(data)
    data = data.squeeze(0)

    for i in range(data.shape[1]):
        signal = data[:,i].cpu().numpy()
        seq_len = len(signal)
        scales = np.arange(1, seq_len -1)
        coeffs, freqs = pywt.cwt(signal, scales, 'morl')
        energy = np.mean(np.abs(coeffs), axis=1)
        periods = 1 / freqs
        period = int(periods[np.argmax(energy)])
        print(period)

