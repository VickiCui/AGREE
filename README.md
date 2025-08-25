# Attention Grounded Enhancement for Visual Document Retrieval

A fine-grained visual document retrieval model enhanced by MLLM attention grounding.
![AGREE Architecture](assets/agree_architecuture.pdf)

## Setup

We conducted all experiments using Python 3.10 and PyTorch 2.5. The code is compatible with Python ≥3.9 and recent versions of PyTorch. To set up the environment, run:

```bash
bash environment.sh
```

## Usage

### Annotating Attention
Generate attention annotations for query-image pairs, which serve as local grounding supervision during model training.

See: `utils/get_attention/README_get_attention.md` for full instructions.

### Training

All training configurations are located in `scripts/configs/` and use the [configue](https://github.com/illuin-tech/configue) package for straightforward configuration. These YAML files define model architecture, training hyperparameters, and data pipelines. 

To start training, use the `scripts/train/train_colbert.py` script with a config file.

#### Local training

```bash
USE_LOCAL_DATASET=0 python scripts/train/train_colbert.py scripts/configs/qwen2_5/training_config_agreeqwen2_5.yaml
```
> **Note**: Set `USE_LOCAL_DATASET=1` to load datasets from a local path instead of downloading from the Hugging Face Hub.

or using `accelerate`:

```bash
accelerate launch scripts/train/train_colbert.py scripts/configs/qwen2_5/training_config_agreeqwen2_5.yaml
```

### Evaluation

Run batch evaluation on benchmark datasets, results will be saved to `experiments/test_results/` in default:

```bash
bash scripts/test/test_batch.sh
```

Modify the script to customize datasets or model checkpoints.

### Inference Interface

Models trained with attention grounding (e.g., using the training script) can be evaluated using the standard ColPali-compatible interface. Below is an example of how to load and use such a model for retrieval.

```python
import torch
from PIL import Image

from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

model_name = "./experiments/runs/agreeqwen2_5"

model = ColQwen2_5.from_pretrained(
    model_name,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",  # or "mps" if on Apple Silicon
).eval()

processor = ColQwen2_5_Processor.from_pretrained(model_name)

# Your inputs
images = [
    Image.new("RGB", (128, 128), color="white"),
    Image.new("RGB", (64, 32), color="black"),
]
queries = [
    "Is attention really all you need?",
    "Do mllms know where to look?"
]

# Process the inputs
batch_images = processor.process_images(images).to(model.device)
batch_queries = processor.process_queries(queries).to(model.device)

# Forward pass
with torch.no_grad():
    image_embeddings = model(**batch_images)
    query_embeddings = model(**batch_queries)

scores = processor.score_multi_vector(query_embeddings, image_embeddings)

```

### Qualitative and Quantitative Analysis
Scripts for analyzing attentions and similarity maps are located in `./notebooks`.

1. `./notebooks/qualitative_analysis_similarity.ipynb`: By superimposing the late interaction similarity maps on top of the original image, we can visualize the most salient image patches with respect to the whole query, yielding interpretable insights into model focus zones.

2. `./notebooks/quantitative_analysis_similarity.ipynb`: By analyzing the coverage of human-annotated regions by the top-k% highest-scoring patches in the similarity map, we can get the consistency degree between similarity and human judgment, yielding insights into the retriever’s similarity map interpretability 

3. `./notebooks/qualitative_analysis_attention.ipynb`: By superimposing the attention maps on top of the original image, we can visualize the most salient image patches with respect to the whole query, yielding interpretable insights into MLLM focus zones.

4. `./notebooks/quantitative_analysis_attention.ipynb`: By analyzing the coverage of human-annotated regions by the top-k% highest-scoring patches in the attention map, we can get the consistency degree between attention and human judgment, yielding insights into the MLLM attention quality. 


## Acknowledgements

We gratefully acknowledge the following open-source projects, which served as key components of our training and testing pipeline:

- **[ColPali](https://github.com/illuin-tech/colpali)**: a framework for multi-vector vision-language retrieval.  
- **[vidore-benchmark](https://github.com/illuin-tech/vidore-benchmark)**: a benchmark suite for visual document retrieval.

We thank all authors and contributors for making their code and models publicly available.
