# LPFM

## Introduction
LPFM introduces a **global long-term pattern extraction and prediction** approach to tackle the challenges of long-term time series forecasting (LTSF). By leveraging downsampling and seasonal-trend decomposition, LPFM captures extensive temporal dependencies that traditional fixed-length sliding windows struggle with. To predict future patterns, LPFM adapts to dynamic variations in long-term patterns using least squares regression. Then, we introduce a residual learning technique to model the residual components of long-term patterns, enhancing prediction robustness and accuracy. Compared to existing models, LPFM efficiently integrates global and local patterns, making it more adaptable to complex real-world scenarios.

![framework](fig/framework.jpg)

We conduct extensive experiments to evaluate the performance and efficiency of our model on six widely-used time series datasets. The results demonstrate that LPFM consistently outperforms state-of-the-art baselines in both accuracy and robustness.

Forecasting results:

![predictions](fig/predictions.jpg)

## Usage


### Environment Requirements

To get started, ensure you have Conda installed on your system and follow these steps to set up the environment:

```
conda create -n LPFM python=3.8
conda activate LPFM
pip install -r requirements.txt
```

### Data Preparation

All the 6 datasets are available from the following sources:

The ETTh1, ETTh2, ETTm1, ETTm2, and Electricity datasets: Available at the [Google Driver](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy) provided by Autoformer.

The Weather dataset: Available on [Kaggle](https://www.kaggle.com/datasets/parthdande/timeseries-weather-dataset).

Ensure that the datasets are downloaded and stored in the correct directories before running experiments.

### Training Example

We provide scripts for LPFM. You can easily reproduce the results from the paper by running the provided script command.

```
sh ./scripts/LPFM/forecasting/etth1.sh
```

## Acknowledgement

We gratefully acknowledge the following GitHub repositories for their valuable codebases and datasets:

https://github.com/ACAT-SCUT/CycleNet

https://github.com/lss-1138/SparseTSF

https://github.com/yuqinie98/patchtst

https://github.com/cure-lab/LTSF-Linear

https://github.com/ts-kim/RevIN

