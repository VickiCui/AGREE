#!/bin/bash

MODELS=(
    "./experiments/runs/agreeqwen2_5"
)

MODEL_CLASSES=(
    "colqwen2_5"
)

if [[ ${#MODELS[@]} -ne ${#MODEL_CLASSES[@]} ]]; then
    echo "Error: The number of models and model classes do not match!"
    exit 1
fi

for i in "${!MODELS[@]}"; do
    MODEL="${MODELS[$i]}"
    MODEL_CLASS="${MODEL_CLASSES[$i]}"

    echo "Running $MODEL with class $MODEL_CLASS"

    python test_batch.py \
        --model_name="$MODEL" \
        --model_class="$MODEL_CLASS"
done