python learn_audio.py --accelerator auto --devices auto --num-workers 4 --max-steps 250000 --num-samples 5 --sample-rate 16000 --batch-size 16 --loss-type esd --stopgrad-type convex --dataset commonvoice --clip-seconds 5.0 --model-size large
python learn_audio.py --accelerator auto --devices auto --num-workers 4 --max-steps 250000 --num-samples 5 --sample-rate 16000 --batch-size 16 --loss-type psd --stopgrad-type convex --dataset commonvoice --clip-seconds 5.0 --model-size large

