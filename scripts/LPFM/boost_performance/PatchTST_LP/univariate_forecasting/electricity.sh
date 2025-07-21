model_name=PatchTST_LP

root_path_name=./dataset/
data_path_name=electricity.csv
model_id_name=Electricity
data_name=custom

# 336 720 1440 0.001
# 2160 0.0001
seq_len=96
for pred_len in  336 720 1440
do
for random_seed in 2021
do
    python -u run.py \
      --random_seed $random_seed \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name_$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features S \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 1 \
      --e_layers 3 \
      --n_heads 4 \
      --d_model 16 \
      --d_ff 128 \
      --dropout 0.3\
      --fc_dropout 0.3\
      --head_dropout 0\
      --patch_len 16\
      --stride 8\
      --des 'Exp' \
      --Q_s 96 \
      --threshold 0.05\
      --train_epochs 10\
      --lradj 'type3'\
      --itr 1 --batch_size 128 --learning_rate 0.001 
done
done






for pred_len in  2160
do
for random_seed in 2021
do
    python -u run.py \
      --random_seed $random_seed \
      --is_training 1 \
      --root_path $root_path_name \
      --data_path $data_path_name \
      --model_id $model_id_name_$seq_len'_'$pred_len \
      --model $model_name \
      --data $data_name \
      --features S \
      --seq_len $seq_len \
      --pred_len $pred_len \
      --enc_in 1 \
      --e_layers 3 \
      --n_heads 4 \
      --d_model 16 \
      --d_ff 128 \
      --dropout 0.3\
      --fc_dropout 0.3\
      --head_dropout 0\
      --patch_len 16\
      --stride 8\
      --des 'Exp' \
      --Q_s 96 \
      --threshold 0.05\
      --train_epochs 10\
      --lradj 'type3'\
      --itr 1 --batch_size 128 --learning_rate 0.0001 
done
done




