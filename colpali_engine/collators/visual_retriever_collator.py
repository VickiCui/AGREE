from typing import Any, Dict, List, Union, cast

from PIL.Image import Image

from colpali_engine.models.idefics_2 import ColIdefics2Processor
from colpali_engine.models.paligemma import ColPaliProcessor
from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor
import lmdb
import pickle
import torch
import json

class Lmdb():
    def __init__(self, lmdb_file, readonly=True):
        if readonly:
            self.env = lmdb.open(lmdb_file, lock=False,
                                 readonly=True, create=False)
            self.txn = self.env.begin(buffers=True)
        else:
            # prepro
            self.env = lmdb.open(lmdb_file, readonly=False, create=True,
                                 map_size=4 * 1024**4)
            self.txn = self.env.begin(write=True)

    def get(self, image_id):
        key = str(image_id).encode()
        c = self.txn.get(key)
        if not c:
            return None
        image_info = pickle.loads(c)
        return image_info

    def exist(self, image_id):
        key = str(image_id).encode()
        c = self.txn.get(key)
        if not c:
            return False
        else:
            return True

    def get_keys(self):
        keys = []
        for k,v in self.txn.cursor():
            keys.append(bytes(k).decode("utf-8"))
        return keys

    def __del__(self):
        self.env.close()

class VisualRetrieverCollator:
    """
    Collator for training vision retrieval models.
    """

    def __init__(
        self,
        processor: BaseVisualRetrieverProcessor,
        max_length: int = 2048,
        lmdb_path: str = None,
        subset_keys: str = None
    ):
        self.processor = processor
        self.image_token_id = None
        self.max_length = max_length

        if isinstance(self.processor, ColPaliProcessor) or isinstance(self.processor, ColIdefics2Processor):
            self.image_token_id = self.processor.tokenizer.additional_special_tokens_ids[
                self.processor.tokenizer.additional_special_tokens.index("<image>")
            ]

        if isinstance(self.processor, ColPaliProcessor):
            if self.processor.tokenizer.padding_side != "right":
                print("Setting padding side to right")
                self.processor.tokenizer.padding_side = "right"

        self.lmdb = Lmdb(lmdb_path) if lmdb_path is not None else None
        print(f"Loaded attention from LMDB path: {lmdb_path}")

        if subset_keys is not None and subset_keys.lower().strip() != "none":
            with open(subset_keys, "r") as f:
                self.subset_keys = json.load(f)
            self.subset_keys = set(self.subset_keys)
            print(f"Loaded subset keys from: {subset_keys}")
        else:
            self.subset_keys = None

    def __call__(
        self,
        examples: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Collate function for the vision retriever associated to the collator's processor.
        """
        # Placeholders
        texts_query: Union[List[str], List[None], List[Union[str, None]]] = []  # some documents don't have a query
        images: List[Image] = []
        neg_images: List[Image] = []
        mllm_attentions = []

        if self.processor is None or not isinstance(self.processor, BaseVisualRetrieverProcessor):
            raise ValueError("Processor should be provided for vision collator.")

        # Process each example
        for example in examples:
            texts_query.append(example["query"])
            if example["image"] is None:
                raise ValueError("Image is None - This collator does not support None images yet.")

            images.append(cast(Image, example["image"]))

            if "neg_image" in example and example["neg_image"] is not None:
                neg_images.append(cast(Image, example["neg_image"]))

            if self.lmdb is not None:
                question, image_filename = example["query"], example["image_filename"]
                key = f"{question}_{image_filename}"
                if self.subset_keys is not None and key not in self.subset_keys:
                    mllm_attn = torch.tensor([])
                else:
                    mllm_attn = self.lmdb.get(key)
                    if mllm_attn is None:
                        mllm_attn = torch.tensor([])
                    else:
                        mllm_attn = torch.tensor(mllm_attn["normalized_average_attention"])
                mllm_attentions.append(mllm_attn)

        # Process the documents
        batch_doc = self.processor.process_images(
            images=images,
        )

        # Process the negative documents (if available)
        batch_neg_doc = None
        if len(neg_images) > 0:
            batch_neg_doc = self.processor.process_images(
                images=neg_images,
            )

        # Process the queries
        batch_query = None

        if all([t is None for t in texts_query]):
            # print("All queries are `None`. Returning `None` for all queries.")
            pass
        elif any([t is None for t in texts_query]):
            # If it's the first query that is not None but the rest are None, then it's hard negatives.
            raise ValueError("Some queries are None. This collator does not support None queries yet.")
        else:
            texts_query = cast(List[str], texts_query)
            batch_query = self.processor.process_queries(
                queries=texts_query,
                max_length=self.max_length,
            )

        # Prefix each key with "doc_" or "query_" to avoid key conflicts
        batch_all = {f"doc_{k}": v for k, v in batch_doc.items()}
        if batch_query is not None:
            batch_query = {f"query_{k}": v for k, v in batch_query.items()}
            batch_all.update(batch_query)
            del batch_query
        if batch_neg_doc is not None:
            batch_neg_doc = {f"neg_doc_{k}": v for k, v in batch_neg_doc.items()}
            batch_all.update(batch_neg_doc)

        if mllm_attentions:
            lens = [seq.size(0) for seq in mllm_attentions]
            mllm_attentions = torch.nn.utils.rnn.pad_sequence(mllm_attentions, batch_first=True)
            batch_all["pos_doc_mllm_attn"] = mllm_attentions
            max_length = mllm_attentions.size(1)
            padding_mask = torch.arange(max_length).expand(len(lens), max_length) < torch.tensor(lens).unsqueeze(1)
            batch_all["pos_doc_mllm_attn_mask"] = padding_mask
            batch_all["pos_doc_image_mask"] = self.processor.get_image_mask(batch_doc)
            batch_all["labels"] = torch.zeros(len(examples))

        del batch_doc

        return batch_all
