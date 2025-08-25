# Attention Map Processing Guide

This guide covers how to generate and preprocess attention maps for attention-grounded training.


## Get attention
```bash
bash ./get_attention_batch.sh
```

## Merge attention splits form multiple lmdbs
If attention maps are generated in parallel across shards:

```bash
python merge_lmdb.py --input_dir ../../experiments/annotated_attention/lmdboutput --output_path ../../data/vidore/colpali_train_attn_2048.lmdb
```

## Downsample attention from 2048 max patch number to 768 max patch number

To reduce patch count (e.g., from 2048 $\rightarrow$ 768) for compatibility with retrieval models:

```bash
python get_down_sample_attn.py --model_name Qwen/Qwen2.5-VL-7B-Instruct --data_path ../../data/vidore/colpali_train_set --input_path ../../data/vidore/colpali_train_attn_2048.lmdb --output_path OUTPUT_LMDB_PATH ../../data/vidore/colpali_train_attn_768.lmdb {--normalize} # --normalize only use for answer-token attention
```