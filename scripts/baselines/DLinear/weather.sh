
if [ ! -d "./logs" ]; then
    mkdir ./logs
fi

if [ ! -d "./logs/LongForecasting" ]; then
    mkdir ./logs/LongForecasting
fi
seq_len=96
model_name=DLinear

python -u run_longExp.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Weather_dataset.csv \
  --model_id weather_$seq_len'_'336 \
  --model $model_name \
  --data custom \
  --features S \
  --target 'temperature'\
  --seq_len $seq_len \
  --pred_len 336 \
  --enc_in 1 \
  --des 'Exp' \
  --itr 1 --batch_size 16  

python -u run_longExp.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Weather_dataset.csv \
  --model_id weather_$seq_len'_'720 \
  --model $model_name \
  --data custom \
  --features S \
  --target 'temperature'\
  --seq_len $seq_len \
  --pred_len 720 \
  --enc_in 1 \
  --des 'Exp' \
  --itr 1 --batch_size 16  

python -u run_longExp.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Weather_dataset.csv \
  --model_id weather_$seq_len'_'1440 \
  --model $model_name \
  --data custom \
  --features S \
  --target 'temperature'\
  --seq_len $seq_len \
  --pred_len 1440 \
  --enc_in 1 \
  --des 'Exp' \
  --itr 1 --batch_size 16  

python -u run_longExp.py \
  --is_training 1 \
  --root_path ./dataset/ \
  --data_path Weather_dataset.csv \
  --model_id weather_$seq_len'_'2160 \
  --model $model_name \
  --data custom \
  --features S \
  --target 'temperature'\
  --seq_len $seq_len \
  --pred_len 2160 \
  --enc_in 1 \
  --des 'Exp' \
  --itr 1 --batch_size 16  
