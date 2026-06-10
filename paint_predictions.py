import numpy as np
import torch
import matplotlib.pyplot as plt

preds_2021 = np.load('./results/ETTh1_96_1440_LPFM_ETTh1_ftS_sl96_pl1440_cycle24_mlp_seed2021/pred.npy')   
preds_2022 = np.load('./results/ETTh1_96_1440_LPFM_ETTh1_ftS_sl96_pl1440_cycle24_mlp_seed2022/pred.npy')  
preds_2023 = np.load('./results/ETTh1_96_1440_LPFM_ETTh1_ftS_sl96_pl1440_cycle24_mlp_seed2023/pred.npy')  
preds_2024 = np.load('./results/ETTh1_96_1440_LPFM_ETTh1_ftS_sl96_pl1440_cycle24_mlp_seed2024/pred.npy')   
preds_2025 = np.load('./results/ETTh1_96_1440_LPFM_ETTh1_ftS_sl96_pl1440_cycle24_mlp_seed2025/pred.npy')  
true = np.load('./results/ETTh1_96_1440_LPFM_ETTh1_ftS_sl96_pl1440_cycle24_mlp_seed2024/true.npy')   
input = np.load('./results/ETTh1_96_1440_LPFM_ETTh1_ftS_sl96_pl1440_cycle24_mlp_seed2021/x.npy') 

b = 192
preds = np.concatenate(
    [preds_2021, preds_2022, preds_2023, preds_2024, preds_2025],
    axis=-1 )

pred_mean = preds.mean(axis=-1)[b,:]
pred_std  = preds.std(axis=-1)[b,:]
true = true[b,:]
input = input[b,:].reshape(-1)
pred_mean =  np.concatenate([input, pred_mean], axis=0)

x = np.arange(len(pred_mean))

plt.figure()
plt.plot(x[96:], true, label='GroundTruth', linewidth=2)
if preds is not None:
    plt.plot(x, pred_mean, label='Prediction', linewidth=2)


plt.fill_between(
    x[96:],
    pred_mean[96:] - pred_std,
    pred_mean[96:] + pred_std,
    alpha=0.3,
    color='orange',
)
plt.legend(loc='upper right')
plt.savefig('./fig/etth1.pdf', bbox_inches='tight')


preds_2021 = np.load('./results/ETTh2_96_720_LPFM_ETTh2_ftS_sl96_pl720_cycle24_mlp_seed2021/pred.npy')   
preds_2022 = np.load('./results/ETTh2_96_720_LPFM_ETTh2_ftS_sl96_pl720_cycle24_mlp_seed2022/pred.npy')   
preds_2023 = np.load('./results/ETTh2_96_720_LPFM_ETTh2_ftS_sl96_pl720_cycle24_mlp_seed2023/pred.npy')    
preds_2024 = np.load('./results/ETTh2_96_720_LPFM_ETTh2_ftS_sl96_pl720_cycle24_mlp_seed2024/pred.npy')    
preds_2025 = np.load('./results/ETTh2_96_720_LPFM_ETTh2_ftS_sl96_pl720_cycle24_mlp_seed2025/pred.npy')    
true = np.load('./results/ETTh2_96_720_LPFM_ETTh2_ftS_sl96_pl720_cycle24_mlp_seed2021/true.npy')    
input = np.load('./results/ETTh2_96_720_LPFM_ETTh2_ftS_sl96_pl720_cycle24_mlp_seed2021/x.npy') 

b = 1376
preds = np.concatenate(
    [preds_2021, preds_2022, preds_2023, preds_2024, preds_2025],
    axis=-1 )
pred_mean = preds.mean(axis=-1)[b,:]
pred_std  = preds.std(axis=-1)[b,:]
true = true[b,:]
input = input[b,:].reshape(-1)
pred_mean =  np.concatenate([input, pred_mean], axis=0)

x = np.arange(len(pred_mean))

plt.figure()
plt.plot(x[96:], true, label='GroundTruth', linewidth=2)
if preds is not None:
    plt.plot(x, pred_mean, label='Prediction', linewidth=2)


plt.fill_between(
    x[96:],
    pred_mean[96:] - pred_std,
    pred_mean[96:] + pred_std,
    alpha=0.3,
    color='orange',
)
plt.legend(loc='upper right')
plt.savefig('./fig/etth2.pdf', bbox_inches='tight')


preds_2021 = np.load('./results/Electricity_96_720_LPFM_custom_ftS_sl96_pl720_cycle24_mlp_seed2021/pred.npy')   
preds_2022 = np.load('./results/Electricity_96_720_LPFM_custom_ftS_sl96_pl720_cycle24_mlp_seed2022/pred.npy') 
preds_2023 = np.load('./results/Electricity_96_720_LPFM_custom_ftS_sl96_pl720_cycle24_mlp_seed2023/pred.npy')   
preds_2024 = np.load('./results/Electricity_96_720_LPFM_custom_ftS_sl96_pl720_cycle24_mlp_seed2024/pred.npy') 
preds_2025 = np.load('./results/Electricity_96_720_LPFM_custom_ftS_sl96_pl720_cycle24_mlp_seed2025/pred.npy')    
true = np.load('./results/Electricity_96_720_LPFM_custom_ftS_sl96_pl720_cycle24_mlp_seed2021/true.npy')    
input = np.load('./results/Electricity_96_720_LPFM_custom_ftS_sl96_pl720_cycle24_mlp_seed2021/x.npy') 

b = 224
preds = np.concatenate(
    [preds_2021, preds_2022, preds_2023, preds_2024, preds_2025],
    axis=-1 )
# 计算每个时间点的均值和标准差
pred_mean = preds.mean(axis=-1)[b,:]
pred_std  = preds.std(axis=-1)[b,:]
true = true[b,:]
input = input[b,:].reshape(-1)
pred_mean =  np.concatenate([input, pred_mean], axis=0)

x = np.arange(len(pred_mean))

plt.figure()
plt.plot(x[96:], true, label='GroundTruth', linewidth=2)
if preds is not None:
    plt.plot(x, pred_mean, label='Prediction', linewidth=2)

plt.fill_between(
    x[96:],
    pred_mean[96:] - pred_std,
    pred_mean[96:] + pred_std,
    alpha=0.3,
    color='orange',
)
plt.legend(loc='upper right')
plt.savefig('./fig/ECL.pdf', bbox_inches='tight')




preds_2021 = np.load('./results/Weather_dataset_96_336_LPFM_custom_ftS_sl96_pl336_cycle24_mlp_seed2021/pred.npy')   
preds_2022 = np.load('./results/Weather_dataset_96_336_LPFM_custom_ftS_sl96_pl336_cycle24_mlp_seed2022/pred.npy') 
preds_2023 = np.load('./results/Weather_dataset_96_336_LPFM_custom_ftS_sl96_pl336_cycle24_mlp_seed2023/pred.npy')   
preds_2024 = np.load('./results/Weather_dataset_96_336_LPFM_custom_ftS_sl96_pl336_cycle24_mlp_seed2024/pred.npy') 
preds_2025 = np.load('./results/Weather_dataset_96_336_LPFM_custom_ftS_sl96_pl336_cycle24_mlp_seed2025/pred.npy')    
true = np.load('./results/Weather_dataset_96_336_LPFM_custom_ftS_sl96_pl336_cycle24_mlp_seed2023/true.npy')    
input = np.load('./results/Weather_dataset_96_336_LPFM_custom_ftS_sl96_pl336_cycle24_mlp_seed2024/x.npy') 

b = 192*32
preds = np.concatenate(
    [preds_2021, preds_2022, preds_2023, preds_2024, preds_2025],
    axis=-1 )
pred_mean = preds.mean(axis=-1)[b,:]
pred_std  = preds.std(axis=-1)[b,:]
true = true[b,:]
input = input[b,:].reshape(-1)
pred_mean =  np.concatenate([input, pred_mean], axis=0)

x = np.arange(len(pred_mean))

plt.figure()
plt.plot(x[96:], true, label='GroundTruth', linewidth=2)
if preds is not None:
    plt.plot(x, pred_mean, label='Prediction', linewidth=2)


plt.fill_between(
    x[96:],
    pred_mean[96:] - pred_std,
    pred_mean[96:] + pred_std,
    alpha=0.3,
    color='orange',
)
plt.legend(loc='upper right')
plt.savefig('./fig/climate.pdf', bbox_inches='tight')
