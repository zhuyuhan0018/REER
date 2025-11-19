import traceback
import yaml
import json
import os
import sys
import sys
# Ensure the package path is on sys.path
sys.path.insert(0, "/home/yuhan/work/REER_DeepWriter-main/REER_DeepWriter-main")
from synthesize_deep_reasoning import synthesize

CONFIG = "/home/yuhan/work/REER_DeepWriter-main/wholetest/run_config_input2_1.yaml"


def main():
    try:
        cfg = synthesize.load_config(CONFIG)
        cfg["model"]["model_args"]["port"] = 2233
        cfg["judge_model"]["model_args"]["port"] = 22233
        cfg["model"]["model_name"] = "/mnt/nvme/quan/LLM-Models/qwen2-5-32b-instruct/"
        cfg["judge_model"]["model_name"] = "/mnt/nvme/quan/LLM-Models/qwen3-8b-base/"

        # load tokenizers and LM instances as in synthesize.main
        import transformers
        synthesize.lm_tokenizer = transformers.AutoTokenizer.from_pretrained(cfg["model"]["model_name"], use_fast=True, padding_side="right", truncation_side="right")
        synthesize.lm_model = synthesize.LM(model_type=cfg["model"]["model_type"], model_name=cfg["model"]["model_name"], num_rollouts=cfg["processing"]["num_rollouts"], tokenizer=synthesize.lm_tokenizer, **cfg["model"]["model_args"])

        if cfg["judge_model"]["use"]:
            synthesize.post_tokenizer = transformers.AutoTokenizer.from_pretrained(cfg["judge_model"]["model_name"], use_fast=True, padding_side="right", truncation_side="right")
            synthesize.post_model = synthesize.LM(model_type=cfg["judge_model"]["model_type"], model_name=cfg["judge_model"]["model_name"], num_rollouts=cfg["processing"]["num_rollouts"], tokenizer=synthesize.lm_tokenizer, **cfg["judge_model"]["model_args"])
        else:
            synthesize.post_tokenizer, synthesize.post_model = synthesize.lm_tokenizer, synthesize.lm_model

        # load data
        path = cfg['input']['file_path']
        data = json.load(open(path))
        for entry in data:
            entry['extra_info'] = {'index': entry['index']}

        item = {str(k): v for k, v in dict(data[0]).items()}
        print('Invoking _process_item_impl for uid=', item.get('extra_info',{}).get('index'))
        try:
            synthesize._process_item_impl(item, cfg['output']['file_prefix'], 0, cfg['processing']['num_rollouts'], cfg)
        except Exception as e:
            print('Caught exception during processing:')
            traceback.print_exc()
            sys.exit(1)
        print('Done without exception')
    except Exception:
        traceback.print_exc()

if __name__ == '__main__':
    main()
