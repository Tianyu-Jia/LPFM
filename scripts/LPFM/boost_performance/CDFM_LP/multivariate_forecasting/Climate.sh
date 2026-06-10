
model_name=CDFM_iTrans_LP

root_path_name=./dataset/
data_path_name=Weather_dataset.csv
model_id_name=Weather_dataset
data_name=custom
alpha=1

seq_len=96
for pred_len in 336 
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
      --features M \
      --target 'temperature'\
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 15 \
      --Q_s 120 \
      --n 4 \
      --threshold 0.05\
      --train_epochs 30 \
      --alpha $alpha\
      --init_type 0\
      --patience 10 \
      --e_layers 3 \
      --dec_in 15 \
      --c_out 15 \
      --des 'Exp' \
      --d_model 512 \
      --d_ff 512 \
      --pre_epochs 0\
      --lradj 'type1'\
      --dropout 0.1\
      --itr 1 --batch_size 256 --learning_rate 0.0005 --random_seed $random_seed
done
done