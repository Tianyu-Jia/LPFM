model_name=RLinear

root_path_name=./dataset/
data_path_name=Weather_dataset.csv
model_id_name=Weather_dataset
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
      --target 'temperature'\
      --seq_len $seq_len \
      --pred_len $pred_len \
      --channel 1 \
      --train_epochs 10 \
      --patience 10 \
      --rev \
      --itr 1 --batch_size 256 --learning_rate 0.01
done
