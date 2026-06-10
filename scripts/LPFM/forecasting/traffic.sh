model_name=LPFM

root_path_name=./dataset/
data_path_name=traffic.csv
model_id_name=Traffic
data_name=traffic


seq_len=96
for pred_len in 336 720 1440 
do
for random_seed in 2021 2022 2023 2024 2025
do
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features S \
      --target 'OT'\
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 1 \
      --Q_s 96 \
      --n 1 \
      --threshold 0.05\
      --train_epochs 30 \
      --patience 10 \
      --Q_l 6\
      --use_revin 0\
      --itr 1 --batch_size 16 --learning_rate 0.005 --random_seed $random_seed
done
done