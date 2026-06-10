model_name=CycleNet

root_path_name=./dataset/
data_path_name=electricity.csv
model_id_name=Electricity
data_name=custom


model_type='mlp'
seq_len=96
for pred_len in 336 720 1440 2160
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
      --target 'OT'\
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 1 \
      --c_out 1\
      --cycle 168 \
      --model_type $model_type \
      --train_epochs 30 \
      --patience 10 \
      --beta 0.2\
      --rda 16 \
      --rdb 4 \
      --itr 1 --batch_size 128 --learning_rate 0.001 --random_seed $random_seed
done
done

