model_name=RLinear_LP

root_path_name=./dataset/
data_path_name=ETTh2.csv
model_id_name=ETTh2
data_name=ETTh2

seq_len=96

# 336 720: 128 0.01
# 1440 2160: 128 0.0001
for pred_len in 336 720
do
for random_seed in 2021
do
    python -u run.py \
      --is_training 1\
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --Q_s 24 \
      --train_epochs 30 \
      --patience 20 \
      --itr 1 --batch_size 128 --learning_rate 0.01 --random_seed $random_seed
done
done



for pred_len in 1440  2160
do
for random_seed in 2021
do
    python -u run.py \
      --is_training 1\
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name'_'$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features M \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 7 \
      --Q_s 24 \
      --train_epochs 30 \
      --patience 20 \
      --itr 1 --batch_size 128 --learning_rate 0.0001 --random_seed $random_seed
done
done


