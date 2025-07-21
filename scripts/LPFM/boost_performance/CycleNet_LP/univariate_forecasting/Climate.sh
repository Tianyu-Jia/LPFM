model_name=CycleNet

root_path_name=./dataset/
data_path_name=Weather_dataset.csv
model_id_name=Weather_dataset
data_name=custom


model_type='linear'
seq_len=96
for pred_len in  336 720 1440 2160
do
for random_seed in 2021
do
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features S \
      --target 'temperature'\
      --seq_len $seq_len \
      --pred_len $pred_len \
      --n 4\
      --enc_in 1 \
      --Q_s 120 \
      --cycle 24 \
      --threshold 0.05\
      --model_type $model_type \
      --train_epochs 30 \
      --patience 10 \
      --use_revin 0\
      --itr 1 --batch_size 256 --learning_rate 0.01 --random_seed $random_seed
done
done

