model_name=SparseTSF

root_path_name=./dataset/
data_path_name=Weather_dataset.csv
model_id_name=Weather_dataset
data_name=custom

model_type='linear'
seq_len=96
for pred_len in 336 720 1440 2160
do
    python -u run_longExp.py \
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
    --period_len 24 \
    --enc_in 1 \
    --train_epochs 10 \
    --patience 30 \
    --itr 1 --batch_size 256 --learning_rate 0.01
done



# revIn 

root_path_name=./dataset/
data_path_name=Weather_dataset.csv
model_id_name=Weather_dataset
data_name=custom

for pred_len in 336 720 1440 2160
do
    python -u run.py \
    --task_name long_term_forecast \
    --is_training 1 \
    --root_path ./dataset/ \
    --data_path Weather_dataset.csv\
    --model_id 'weather_96_'$pred_len \
    --model $model_name \
    --data custom \
    --features M \
    --seq_len $seq_len \
    --label_len 0 \
    --pred_len $pred_len \
    --e_layers $e_layers \
    --d_layers 1 \
    --factor 3 \
    --enc_in 21 \
    --dec_in 21 \
    --c_out 21 \
    --des 'Exp' \
    --itr 1 \
    --d_model $d_model \
    --d_ff $d_ff \
    --batch_size 256 \
    --learning_rate $learning_rate \
    --train_epochs $train_epochs \
    --patience $patience \
    --down_sampling_layers $down_sampling_layers \
    --down_sampling_method avg \
    --down_sampling_window $down_sampling_window
done
