from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
# 将数据集缓存到指定目录
ds = load_dataset("m-a-p/DeepWriting-20K", cache_dir="./my_datasets")
