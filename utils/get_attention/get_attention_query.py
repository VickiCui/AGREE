
import os
import ast
import argparse
import math 
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from qwen_vl_utils import process_vision_info
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import pickle
from tqdm import tqdm
from io import BytesIO
import base64
from datasets import load_from_disk, load_dataset
import lmdb
from PIL import Image

def get_inputs(processor, messages_query):
    image_inputs, _ = process_vision_info(messages_query)
    
    text_query = processor.apply_chat_template(
        messages_query,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = processor(
        text=[text_query],
        images=image_inputs,
        padding=True,
        return_tensors="pt",
    )
    return inputs

def find_nth_token(token_ids, target_token, n):
    positions = [i for i, x in enumerate(token_ids) if x == target_token]
    return positions[n-1] if len(positions) >= n else None
    
def get_attention(processor, model, data, pixel_num=2048, output_response=False):
    prompt = "{} {}"
    
    image_path, question, image, answer = data["image_filename"], data["query"], data["image"], data["answer"]
    try:
        if data["options"] is not None and answer.replace(".", "").strip().lower() in ["a", "b", "c", "d"]:
            options = ast.literal_eval(data["options"])
            answer =options[ord(answer.replace(".", "").strip().lower()) - ord("a")]
    except:
        answer = data["answer"]

    if output_response:
        print("query: ", data["query"])
        print("options: ", data["options"])
        print("answer: ", data["answer"])
        print(prompt.format(question, answer))
        print()

    # query inputs
    messages_query = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image, "max_pixels": pixel_num*28*28},
                {"type": "text", "text": prompt.format(question, answer)},
            ],
        }
    ]
    
    image_inputs, _ = process_vision_info(messages_query)

    inputs = get_inputs(processor, messages_query)

    # general inputs
    # image_blank = Image.new(image.mode, image.size, color='white')
    
    messages_general = [
        {
            "role": "user",
            "content": [
                {"type": "image","image": image, "max_pixels": pixel_num*28*28},
                {"type": "text", "text": "Write a general description of the image."},
            ],
        }
    ]
    general_inputs = get_inputs(processor, messages_general)
    
    with torch.no_grad():
        vision_start_token_id = processor.tokenizer.convert_tokens_to_ids('<|vision_start|>')
        vision_end_token_id = processor.tokenizer.convert_tokens_to_ids('<|vision_end|>')
        pos = inputs['input_ids'].tolist()[0].index(vision_start_token_id) + 1
        pos_end = inputs['input_ids'].tolist()[0].index(vision_end_token_id)

        text_pos = pos_end + 1
        text_end_token_id = processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
        text_pos_end = find_nth_token(inputs['input_ids'].tolist()[0], text_end_token_id, 2)
        text_pos_end_general = find_nth_token(general_inputs['input_ids'].tolist()[0], text_end_token_id, 2)
    
        if torch.cuda.device_count() == 1:
            inputs = inputs.to("cuda")
        output = model(**inputs, output_attentions=True)
        if torch.cuda.device_count() == 1:
            general_inputs = general_inputs.to("cuda")
        general_output = model(**general_inputs, output_attentions=True)

        attention_nums = len(output.attentions)
        attention_from_each_layer = []
        general_attention_from_each_layer = []
        for i in range(attention_nums):
            #attentions shape: bsz, head, seq_len, seq_len
            att = output.attentions[i][0, :, text_pos:text_pos_end, pos:pos_end].mean(dim=0).mean(dim=0) # image_len
            # att = att.to(torch.float32).detach().cpu().numpy()
            attention_from_each_layer.append(att)

            general_att = general_output.attentions[i][0, :, text_pos:text_pos_end_general, pos:pos_end].mean(dim=0).mean(dim=0) # image_len
            # general_att = general_att.to(torch.float32).detach().cpu().numpy()
            general_attention_from_each_layer.append(general_att)
        attention_from_each_layer = torch.stack(attention_from_each_layer).to(torch.float32).detach().cpu().numpy()
        general_attention_from_each_layer = torch.stack(general_attention_from_each_layer).to(torch.float32).detach().cpu().numpy()

    return attention_from_each_layer, general_attention_from_each_layer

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

def image_to_base64(img, format='PNG'):
    # Create an in-memory buffer to hold the image data
    buffer = BytesIO()
    # Save the image to the buffer in the specified format (e.g., PNG)
    img.save(buffer, format=format)
    # Retrieve the binary image data from the buffer
    img_bytes = buffer.getvalue()
    # Encode the binary data as a Base64 string
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
    return img_base64

def main(args):
    # default: Load the model on the available device(s)
    filter_lmdb = None
    if args.filter_path is not None:
        print("Loading filter")
        filter_lmdb = Lmdb(args.filter_path)

    print("Loading model")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name, device_map="balanced", attn_implementation="eager", torch_dtype="auto", 
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model_name)

    # load data
    print("Loading data")
    if "subset" in args.input_path:
        all_data = load_from_disk(args.input_path)["train"]
    else:
        all_data = load_dataset(args.input_path)["train"]
    
    if args.split is not None:
        remain_idx = [idx for idx, source in enumerate(all_data["source"]) if source == args.split]
        all_data = all_data.select(remain_idx)
    else:
        args.split = "all"

    # split chunk
    if args.num_chunks > 0:
        total_samples = len(all_data)
        chunk_size = math.ceil(total_samples / args.num_chunks)
        start_idx = args.chunk_id * chunk_size
        end_idx = min(start_idx + chunk_size, total_samples)
        all_data = all_data.select(range(start_idx, end_idx))
        print(f"Processing chunk {args.chunk_id} ({len(all_data)} samples, {start_idx} to {end_idx})")

        os.makedirs(f"{args.save_dir}", exist_ok=True)
        output_path = f"{args.save_dir}/{args.split}_attn_{args.max_patch_num}_{args.chunk_id}_of_{args.num_chunks}.lmdb"
        
        print(f"input_path: {args.input_path}")
        print(f"output_path: {output_path}")
    else:
        os.makedirs(f"{args.save_dir}", exist_ok=True)
        output_path = f"{args.save_dir}/{args.split}_attn_{args.max_patch_num}_0_of_1.lmdb"

        print(f"input_path: {args.input_path}")
        print(f"output_path: {output_path}")

    # if force, delete the output dir and create a new one
    if args.force:
        if os.path.exists(output_path):
            os.system(f"rm -rf {output_path}")
            print(f"Deleted {output_path}")

    env = lmdb.open(output_path, readonly=False, create=True, map_size=4 * 1024**4)
    txn = env.begin(write=True)
    print(f"have made lmdb to {output_path}")

    cnt = 0
    for data in tqdm(all_data):
        question, image_filename = data["query"], data["image_filename"]
        key = f"{question}_{image_filename}"
        c = txn.get(key.encode())
        if c is not None:
            continue
        if filter_lmdb is not None and filter_lmdb.exist(key):
            continue

        attention_from_each_layer, general_attention_from_each_layer = get_attention(
            processor, 
            model, 
            data, 
            output_response=False
        )

        txn.put(key.encode(), pickle.dumps({
            "attention_from_each_layer": attention_from_each_layer,
            "general_attention_from_each_layer": general_attention_from_each_layer,
        }))
        cnt += 1
        if cnt % 10 == 0:
            txn.commit()
            txn = env.begin(write=True)
    txn.commit()
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--max_patch_num", type=int, default=2048)
    parser.add_argument("--input_path", type=str, default="vidore/colpali_train_set")
    parser.add_argument("--filter_path", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--num_chunks", type=int, default=-1, help="-1 means process all data; n means split data in n chunks and process the $chunk_id chunk")
    parser.add_argument("--chunk_id", type=int, default=0, help="the $chunk_id chunk to process")
    parser.add_argument("--force", action="store_true", help="force to process all data")
    parser.add_argument("--save_dir", type=str, default="lmdboutput")
    args = parser.parse_args()

    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print(f"CUDA_VISIBLE_DEVICES = {cuda_visible}")

    print(f"torch.cuda.device_count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    
    main(args)