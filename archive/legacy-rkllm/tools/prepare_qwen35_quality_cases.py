"""Prepare the four recorded no-thinking spot-check prompts through the source tokenizer.

This tiny corpus supports repeatability and is not a general quality benchmark.
Requires tokenizers only on the analysis host.
"""
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New TSV file; metadata is saved beside it as .json')
    a = p.parse_args()
    for path in [a.output, a.output.with_suffix('.json')]:
        if path.exists():
            raise FileExistsError(path)
    tokenizer = Tokenizer.from_file(str(a.model/'tokenizer.json'))
    questions = [('apple', '苹果是什么？用一句话回答。'),
                 ('sum', '只输出答案：17+25等于多少？'),
                 ('multiply', '只输出数字：9乘8等于多少？'),
                 ('water', '水的化学式是什么？请简短回答。')]
    rows = []
    for name, question in questions:
        text = '<|im_start|>user\n'+question+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        rows.append({'name': name, 'question': question, 'input_tokens': len(ids), 'ids': ids})
    a.output.write_text('\n'.join(r['name']+'\t'+','.join(map(str, r['ids'])) for r in rows)+'\n')
    a.output.with_suffix('.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'cases': len(rows), 'output': str(a.output)}))


if __name__ == '__main__':
    main()
