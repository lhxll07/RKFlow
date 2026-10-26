"""Check the original Qwen3.5 weights against exact benchmark input IDs.

Analysis-host oracle only; its latency is not an RK3588 performance measurement.
Requires PyTorch, a Transformers version supporting Qwen3_5ForConditionalGeneration,
and the locally downloaded source model. The recorded experiment used PyTorch
2.11.0+cu128 and Transformers 5.19.0, CPU FP32, eager attention, no sampling.
"""
import argparse
import json
from pathlib import Path
import time
import torch
import transformers
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    torch.set_num_threads(4)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        a.model, local_files_only=True, dtype=torch.float32, attn_implementation='eager')
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    results = []
    for case in json.loads(a.cases.read_text()):
        ids = torch.tensor([case['ids']])
        start = time.monotonic()
        with torch.inference_mode():
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    max_new_tokens=32, do_sample=False,
                                    eos_token_id=[248044, 248046], pad_token_id=248044)
        tokens = output[0, len(case['ids']):].tolist()
        row = {'backend': 'transformers_source_fp32', 'case': case['name'],
               'question': case['question'], 'text': tokenizer.decode(tokens, skip_special_tokens=True),
               'tokens': tokens, 'wall_seconds': time.monotonic()-start}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        results.append(row)
    a.output.write_text(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__,
                                   'dtype': 'float32', 'device': 'host_cpu', 'results': results},
                                  ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
