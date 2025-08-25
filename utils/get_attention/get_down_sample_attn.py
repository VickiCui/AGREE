from transformers import AutoProcessor
import lmdb
import pickle
from io import BytesIO
import base64
from qwen_vl_utils import process_vision_info
import torch
import torch.nn.functional as F
from datasets import load_from_disk, load_dataset
import numpy as np
from tqdm import tqdm
import argparse

def downsample_attention(
    high_res_attention,           # High-quality attention vector [n_tokens]
    high_res_grid_shape,          # High-resolution token grid shape (H_high, W_high)
    target_grid_shape,            # Target low-resolution token grid shape (H_low, W_low) 
    method='adaptive_avg'         # Downsampling method
):
    if isinstance(high_res_grid_shape, np.ndarray):
        high_res_grid_shape = high_res_grid_shape.tolist()
    if isinstance(target_grid_shape, np.ndarray):
        target_grid_shape = target_grid_shape.tolist()

    # Reshape to 2D grid
    high_res_att_2d = high_res_attention.reshape(high_res_grid_shape)  # [H_high, W_high]
    
    # Convert to tensor and downsample
    if isinstance(high_res_att_2d, np.ndarray):
        high_res_att_tensor = torch.tensor(high_res_att_2d, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1, 1, H_high, W_high]
    elif isinstance(high_res_att_2d, torch.Tensor):
        high_res_att_tensor = high_res_att_2d.unsqueeze(0).unsqueeze(0)
    
    if method == 'adaptive_avg':
        downsampled = F.adaptive_avg_pool2d(high_res_att_tensor, target_grid_shape)  # [1, 1, H_low, W_low]
    elif method == 'adaptive_max':
        downsampled = F.adaptive_max_pool2d(high_res_att_tensor, target_grid_shape)  # [1, 1, H_low, W_low]
    else:
        raise ValueError(f"Unsupported method: {method}")
    
    # Convert back to numpy and flatten
    result_2d = downsampled.to(torch.float32).squeeze().detach().cpu().numpy()  # [H_low, W_low]
    return result_2d.flatten()  # [H_low * W_low]
    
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

def prepare_and_process_inputs(image_path, processor, max_pixels=2048*28*28):
    """Prepare query messages and process them into model inputs"""
    # Prepare query messages
    messages_query = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_path, "max_pixels": max_pixels},
                {"type": "text", "text": f"nothing"}
            ]
        }
    ]
    
    # Process into model inputs
    image_inputs, _ = process_vision_info(messages_query)
    
    text_query = processor.apply_chat_template(
      messages_query, tokenize=False, add_generation_prompt=True
    )
    
    model_inputs = processor(
        text=[text_query], images=image_inputs, 
        padding=True, return_tensors="pt"
    )
    
    # Get attention grid shape
    image_inputs_aux = processor.image_processor(images=image_inputs)
    attention_grid_shape = image_inputs_aux["image_grid_thw"].squeeze(0)[1:]/2
    attention_grid_shape = attention_grid_shape.astype(int)
    
    return model_inputs, attention_grid_shape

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
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--data_path", type=str, default="vidore/colpali_train_set")
    parser.add_argument("--input_path", type=str, default="../../data/vidore/colpali_train_attn_2048.lmdb")
    parser.add_argument("--output_path", type=str, default="../../data/vidore/colpali_train_attn_768.lmdb")
    parser.add_argument("--normalize", action='store_true')
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(args.model_name)
    try:
        all_data = load_dataset(args.data_path)["train"]
    except:
        all_data = load_from_disk(args.data_path)["train"]

    lmdb_2048 = Lmdb(args.input_path)

    env = lmdb.open(args.output_path, readonly=False, create=True, map_size=4 * 1024**4)
    txn = env.begin(write=True)

    cnt = 0
    for data in tqdm(all_data):
        image, question, image_filename = data["image"], data["query"], data["image_filename"]
        key = f"{question}_{image_filename}"
        mllm_attn = lmdb_2048.get(key)

        if mllm_attn is not None:
            c = txn.get(key.encode())
            if c:
                continue
            
            base64_image = image_to_base64(image)
            base64_image = f"data:image;base64,{base64_image}"

            # Prepare inputs
            high_res_max_pixels = 2048 * 28 * 28
            low_res_max_pixels = 768 * 28 * 28

            _, high_res_shape = prepare_and_process_inputs(base64_image, processor, high_res_max_pixels)
            _, low_res_shape = prepare_and_process_inputs(base64_image, processor, low_res_max_pixels)

            attn = torch.mean(torch.tensor(mllm_attn["attention_from_each_layer"]), dim=0)
            general_attn = torch.mean(torch.tensor(mllm_attn["general_attention_from_each_layer"]), dim=0)
            if args.normalize:
                mllm_attn = attn / general_attn
            else:
                mllm_attn = attn
            
            down_sampled_mllm_attn =  downsample_attention(mllm_attn, high_res_shape, low_res_shape, method='adaptive_max')

            txn.put(key.encode(), pickle.dumps({
                "normalized_average_attention": down_sampled_mllm_attn,
            }))
            cnt += 1
            if cnt % 100 == 0:
                txn.commit()
                txn = env.begin(write=True)
    txn.commit()
    env.close()