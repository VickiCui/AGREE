import lmdb
import os
import pickle
import argparse
from tqdm import tqdm

def merge_lmdb(input_paths=None, input_dirs=None, output_path=None):
    env = lmdb.open(output_path, readonly=False, create=True, map_size=4 * 1024**4)
    txn = env.begin(write=True)

    input_paths = [] if input_paths is None else input_paths
    if input_dirs is not None:
        for input_dir in input_dirs:
            more_path = os.listdir(input_dir)
            for path in more_path:
                if path.endswith(".lmdb"):
                    input_paths.append(os.path.join(input_dir, path))
    print("To merge:")
    print("\n".join(input_paths))

    cnt = 0
    for path in input_paths:
        env1 = lmdb.open(path, readonly=True)
        txn1 = env1.begin(write=False)
        database1 = txn1.cursor()
        for (key, value) in tqdm(database1, desc=f"merging {path}"):
            txn.put(key, value)
            cnt += 1
            if cnt % 100 == 0:
                txn.commit()
                txn = env.begin(write=True)
        env1.close()
    txn.commit()
    env.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_paths', type=str, nargs='+', default=None)
    parser.add_argument('--input_dirs', type=str, nargs='+', default=None)
    parser.add_argument('--output_path', type=str, default=None)
    args = parser.parse_args()
    merge_lmdb(args.input_paths, args.input_dirs, args.output_path)

