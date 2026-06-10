model_name=RLinear

root_path_name=./dataset/
data_path_name=electricity.csv
model_id_name=electricity
data_name=custom

seq_len=96
for pred_len in 336 720 1440 2160
do
    python -u run.py \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model $model_name \
      --data $data_name \
      --features S \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --channel 1 \
      --train_epochs 30 \
      --patience 5 \
      --rev \
      --itr 1 --batch_size 128 --learning_rate 0.005 
done
