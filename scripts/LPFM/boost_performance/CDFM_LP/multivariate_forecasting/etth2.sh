model_name=CDFM_LP

root_path_name=./dataset/
data_path_name=ETTh2.csv
model_id_name=ETTh2
data_name=ETTh2
alpha=0.7
seq_len=96


# for pred_len in 336 
# do
# for random_seed in 2021
# do
#     python -u run.py \
#       --is_training 1\
#       --root_path $root_path_name \
#       --data_path $data_path_name \
#       --model_id $model_id_name'_'$seq_len'_'$pred_len \
#       --model $model_name \
#       --data $data_name \
#       --features M \
#       --seq_len $seq_len \
#       --pred_len $pred_len \
#       --enc_in 7 \
#       --Q_s 24 \
#       --train_epochs 30 \
#       --patience 20 \
#       --alpha $alpha\
#       --itr 1 --batch_size 32 --learning_rate 0.005 --random_seed $random_seed
# done
# done


for pred_len in 720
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
      --alpha $alpha\
      --pre_epochs 2\
      --itr 1 --batch_size 32 --learning_rate 0.005 --random_seed $random_seed
done
done



for pred_len in 1440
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
      --alpha $alpha\
      --itr 1 --batch_size 128 --learning_rate 0.005 --random_seed $random_seed
done
done


for pred_len in 2160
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
      --alpha $alpha\
      --itr 1 --batch_size 256 --learning_rate 0.0001 --random_seed $random_seed
done
done