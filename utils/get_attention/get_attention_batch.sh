#!/bin/bash

DATA_SPLIT="Infographic-VQA" # ("arxiv_qa", "pdf", "docvqa", "tatdqa", "Infographic-VQA")
NUM_CHUNKS=1 # split the dataset for parallel processing
    
DATASET_PATH="vidore/colpali_train_set"
MODEL_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
SAVE_DIR="../../experiments/annotated_attention/lmdboutput"

mkdir -p "$SAVE_DIR"

for CHUNK_ID in $(seq 0 $((NUM_CHUNKS - 1))); do
    echo "Processing chunk $CHUNK_ID / $NUM_CHUNKS"

    python get_attention_query.py \
        --model_name="$MODEL_PATH" \
        --input_path="$DATASET_PATH" \
        --split="$DATA_SPLIT" \
        --max_patch_num=2048 \
        --num_chunks="$NUM_CHUNKS" \
        --chunk_id="$CHUNK_ID" \
        --save_dir="$SAVE_DIR"
done

echo "All chunks processed."