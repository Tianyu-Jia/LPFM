from collections import Counter
import pandas as pd
from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from models import LPFM, RLinear, RLinear_LP, PatchTST, PatchTST_LP, CycleNet, CycleNet_LP
from utils.tools import EarlyStopping, adjust_learning_rate, visual, test_params_flop
from utils.metrics import metric
from models.DLinear import series_decomp
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.optim import lr_scheduler
import os
import time
import warnings
import matplotlib.pyplot as plt
import torch.nn.functional as F
from scipy.optimize import curve_fit
import pywt
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings('ignore')

class PeriodMLP(nn.Module):
        def __init__(self, period_len, hidden_dim=64):
            super(PeriodMLP, self).__init__()
            self.net = nn.Sequential(
                nn.Linear(period_len, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, period_len)
            )

        def forward(self, x):
            return self.net(x)
        

class Exp_Main(Exp_Basic):
    def __init__(self, args):
        super(Exp_Main, self).__init__(args)

    def sin_fit(self, series):
        T = len(series)
        T_year = self.args.T_year
        threshold = self.args.threshold
        def sine_func(t, A, B, C):
            return A * np.sin(2 * np.pi * t / T_year + C) + B
        t = np.arange(T)
        popt, _ = curve_fit(sine_func, t, series, maxfev=5000)
        sine_fit = sine_func(t, *popt)
        r_squared = 1 - np.var(series - sine_fit) / np.var(series)  
        is_sine_periodic = r_squared > threshold
        return is_sine_periodic

    def _detect_annual_periodicity(self):
        train_data, train_loader = self._get_data('train')
        data = train_data.data_x.copy() 

        channel_mask = []
        for i in range(self.args.enc_in):
            has_periodicity = self.sin_fit(data[:,i])
            channel_mask.append(has_periodicity.reshape(1, -1))

        channel_mask = np.concatenate(channel_mask, axis=0).T
        if self.args.features == 'S':
            channel_mask[0]=True
        return torch.tensor(channel_mask).to(self.device)

    def _get_long_patterns(self, val_test_len=0):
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

        if self.args.Q_l == 0:
            Q_l = self.args.n*period.item()
        else:
            Q_l = self.args.n*self.args.Q_l
        

        self.args.Q_l = Q_l
        data = data[:int(data.shape[0]/Q_l)*Q_l]
        
        data = data.reshape(-1, Q_l, n)

        if data.shape[0]>=2:
            W = []
            for c in range(self.args.enc_in):
                X = data[:-1,:,c]
                next_X =  data[1:,:,c]
                X = X - torch.mean(X, dim=1,keepdim=True)                
                W_c = torch.linalg.pinv(X) @ next_X
                W.append(W_c.reshape(1, -1, Q_l))
                
            W = np.concatenate(W, axis=0)
            W = torch.tensor(W)

            num = int(np.ceil(val_test_len / (self.args.Q_s * Q_l))) + 1
            res = []
            for c in range(self.args.enc_in):
                res_c = []
                X = data[-1,:,c]
                for i in range(num):
                    norm_X = X - torch.mean(X, dim=0,keepdim=True)
                    Y = torch.matmul(norm_X, W[c,:,:])
                    Y = Y + torch.mean(X, dim=0,keepdim=True) 
                
                    res_c.append(Y.reshape(1,-1))
                    X = Y
                res_c =  np.concatenate(res_c, axis=0) 
                res.append(res_c.reshape(-1, Q_l, 1))
        
            res_ =  np.concatenate(res, axis=-1) 
            res = np.concatenate([data, res_], axis=0)
            res = res.reshape(-1,int(Q_l/self.args.n), self.args.enc_in)
        else:
            num = int(np.ceil(val_test_len / (self.args.Q_s * Q_l))) + 1
            res = []
            for c in range(self.args.enc_in):
                res_c = []
                for i in range(num):
                    if i >= data.shape[0]:
                        X = data[-1,:,c]  
                    else:
                        X = data[i,:,c]
                    res_c.append(X.reshape(1,-1))
                res_c = np.concatenate(res_c, axis=0) 
                res.append(res_c.reshape(-1, Q_l, 1))
     
            res_ = np.concatenate(res, axis=-1) 
            res = np.concatenate([data, res_], axis=0)
            

        # ---- Analysis of Extracted Long-term Patterns ----
        # all_data = np.concatenate([train_data.data_x, val_data.data_x, test_data.data_x], axis=0)
        # all_data = all_data[:int(all_data.shape[0]/self.args.Q_s)*self.args.Q_s]
        # all_data = all_data.reshape(-1, self.args.Q_s, n)
        # all_data = torch.tensor(all_data).float()
        # all_data = torch.mean(all_data, dim=1) 
        # smoother = series_decomp(25)
        # all_data = all_data.unsqueeze(0)
        # _, all_data = smoother(all_data)
        # all_data = all_data.squeeze(0)
        # all_data = all_data[:int(all_data.shape[0]/Q_l)*Q_l]
        # all_data = all_data.reshape(-1, Q_l, n)

        # ---- Pearson ----
        # linear_corr = []
        # for i in range(n):
        #     x = all_data[:-1,:, i].reshape(-1)
        #     y = all_data[1:,:, i].reshape(-1)
        #     print(x.shape)
        #     r = torch.corrcoef(torch.stack([x, y]))[0, 1]  # Pearson correlation
        #     linear_corr.append(r.item())
        # linear_corr = np.array(linear_corr)  
        # print(linear_corr)

        # ---- ADF p-value ----
        # p_values = []
        # for i in range(n):
        #     result = adfuller(all_data[:,i].numpy())
        #     p_values.append(result[1])  # p-value
        # print(p_values)
        # ---- Analysis of Extracted Long-term Patterns ----

        # ---- Visualization of the transfer matrix ----
        # W_c = W[0].detach().cpu().numpy()  

        # print(W.shape)
        # plt.figure(figsize=(9, 7))
        # plt.imshow(W_c, aspect='auto', cmap='viridis')
        # plt.xlabel('Current Cycle Time Step', fontsize=22)
        # plt.ylabel('Previous Cycle Time Step', fontsize=22)

        # plt.colorbar(shrink=0.9).ax.tick_params(labelsize=20)
        # plt.xticks(fontsize=22)
        # plt.yticks(fontsize=22)
        # plt.tick_params(axis='both', which='major', labelsize=22)
        # plt.tight_layout()
        # plt.savefig('./fig/Climate.pdf')
        # exit()
        # ---- Visualization of the transfer matrix ----

        return torch.tensor(res).to(self.device)
      

    def _build_model(self):
        self.args.channel_mask = self._detect_annual_periodicity()
        self.args.long_patterns = self._get_long_patterns()

        model_dict = {
            'LPFM': LPFM,
            'RLinear': RLinear,
            'RLinear_LP': RLinear_LP,
            'PatchTST': PatchTST,
            'PatchTST_LP': PatchTST_LP,
            'CycleNet': CycleNet,
            'CycleNet_LP': CycleNet_LP,
            
        }
        model = model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        # calculate memory usage
        total = sum([param.nelement() for param in model.parameters()])
        total += sum(p.numel() for p in model.buffers())
        print("Number of parameters: %.2fK" % (total/(1024))) 
        print("Number of parameters: %.2fM" % (total/(1024*1024))) 
        # exit()
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion, epoch):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, index)in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                index = index.int().to(self.device)

                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'LP', 'CycleNet'}):
                            outputs = self.model(batch_x, index)
                        elif any(substr in self.args.model for substr in
                                 {'Linear', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'LP', 'CycleNet'}):
                        outputs = self.model(batch_x, index)
                    elif any(substr in self.args.model for substr in {'Linear', 'TST'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                pred = outputs.detach().cpu()
                true = batch_y.detach().cpu()

                loss = criterion(pred, true)

                total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        scheduler = lr_scheduler.OneCycleLR(optimizer=model_optim,
                                            steps_per_epoch=train_steps,
                                            pct_start=self.args.pct_start,
                                            epochs=self.args.train_epochs,
                                            max_lr=self.args.learning_rate)

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()
            # max_memory = 0
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, index)in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                index = index.int().to(self.device)


                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)

                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'LP', 'CycleNet'}):
                            outputs = self.model(batch_x, index)
                        elif any(substr in self.args.model for substr in
                                 {'Linear', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                        f_dim = -1 if self.args.features == 'MS' else 0
                        outputs = outputs[:, -self.args.pred_len:, f_dim:]
                        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                        loss = criterion(outputs, batch_y)
                        train_loss.append(loss.item())
                else:
                    if any(substr in self.args.model for substr in {'LP', 'CycleNet'}):
                        outputs = self.model(batch_x, index)
                    elif any(substr in self.args.model for substr in {'Linear', 'TST'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark, batch_y)
                    # print(outputs.shape,batch_y.shape)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]
                    batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)
                    
                    loss = criterion(outputs, batch_y)

                    train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    model_optim.step()

                # current_memory = torch.cuda.max_memory_allocated() / 1024 ** 2
                # max_memory = max(max_memory, current_memory)

                if self.args.lradj == 'TST':
                    adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args, printout=False)
                    scheduler.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion, epoch)
            test_loss = self.vali(test_data, test_loader, criterion, epoch)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if self.args.lradj != 'TST':
                adjust_learning_rate(model_optim, scheduler, epoch + 1, self.args)
            else:
                print('Updating learning rate to {}'.format(scheduler.get_last_lr()[0]))
            
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        # print(f"Max Memory (MB): {max_memory}")

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        inputx = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, index)in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                index = index.int().to(self.device)


                # decoder input
                dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'LP','CycleNet'}):
                            outputs = self.model(batch_x, index)
                        elif any(substr in self.args.model for substr in
                                 {'Linear', 'TST'}):
                            outputs = self.model(batch_x, index)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'LP','CycleNet'}):
                        outputs = self.model(batch_x, index)
                    elif any(substr in self.args.model for substr in {'Linear', 'TST'}):
                        outputs = self.model(batch_x)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]

                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                # print(outputs.shape,batch_y.shape)
                outputs = outputs[:, -self.args.pred_len:, f_dim:]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                outputs = outputs.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()

                pred = outputs  # outputs.detach().cpu().numpy()  # .squeeze()
                true = batch_y  # batch_y.detach().cpu().numpy()  # .squeeze()
                preds.append(pred)
                trues.append(true)
                inputx.append(batch_x.detach().cpu().numpy())
                
                if i % 20 == 0:
                    for j in range(self.args.enc_in):
                        input = batch_x.detach().cpu().numpy()
                        gt = np.concatenate((input[0, :, j], true[0, :, j]), axis=0)
                        pd = np.concatenate((input[0, :, j], pred[0, :, j]), axis=0)
                        visual(gt, pd, os.path.join(folder_path, str(i) + '_' +str(j) + '.pdf'))
                        # np.savetxt(os.path.join(folder_path, str(i) +'_'+str(j) + '.txt'), pd)
                        # np.savetxt(os.path.join(folder_path, str(i) +'_'+str(j) + 'true.txt'), gt)

        if self.args.test_flop:
            test_params_flop(self.model, (batch_x.shape[1], batch_x.shape[2]))
            exit()
        preds = np.concatenate(preds, axis=0)
        trues = np.concatenate(trues, axis=0)
        inputx = np.concatenate(inputx, axis=0)

        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        inputx = inputx.reshape(-1, inputx.shape[-2], inputx.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

    
        # for i in range(self.args.enc_in):
        #     mae, mse, rmse, mape, mspe, rse, corr = metric(preds[:,:,i], trues[:,:,i])
        #     print('i mse:{}, mae:{}'.format(i, mse, mae))
        
        mae, mse, rmse, mape, mspe, rse, corr = metric(preds, trues)
        print('mse:{}, mae:{}'.format(mse, mae))

        f = open("result.txt", 'a')
        f.write(setting + "  \n")
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n')
        f.write('\n')
        f.close()

        # np.save(folder_path + 'metrics.npy', np.array([mae, mse, rmse, mape, mspe,rse, corr]))
        # np.save(folder_path + 'pred.npy', preds)
        # np.save(folder_path + 'true.npy', trues)
        # np.save(folder_path + 'x.npy', inputx)
        return

    def predict(self, setting, load=False):
        pred_data, pred_loader = self._get_data(flag='pred')

        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        preds = []

        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, index) in enumerate(pred_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                index = index.float().to(self.device)
                

                # decoder input
                dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[2]]).float().to(
                    batch_y.device)
                dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                # encoder - decoder
                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        if any(substr in self.args.model for substr in {'LP','CycleNet'}):
                            outputs = self.model(batch_x, index)
                        elif any(substr in self.args.model for substr in
                                 {'Linear', 'TST'}):
                            outputs = self.model(batch_x)
                        else:
                            if self.args.output_attention:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                            else:
                                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                else:
                    if any(substr in self.args.model for substr in {'LP','CycleNet'}):
                        outputs = self.model(batch_x, index)
                    elif any(substr in self.args.model for substr in {'Linear', 'TST'}):
                        outputs = self.model(batch_x, index)
                    else:
                        if self.args.output_attention:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                        else:
                            outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                pred = outputs.detach().cpu().numpy()  # .squeeze()
                preds.append(pred)

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])

        # result save
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + 'real_prediction.npy', preds)

        return
