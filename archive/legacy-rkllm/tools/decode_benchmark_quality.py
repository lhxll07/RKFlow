"""Decode fixed-work benchmark outputs through the source tokenizer.

Stops the displayed answer at the first <|im_end|>/<|endoftext|>, while retaining
all raw IDs. Does not interpret benchmark 'valid' as answer correctness or turn
four examples into a quality score. Requires tokenizers on the analysis host.
"""
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tokenizer', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--report', action='append', required=True, help='Label=report.json; repeat for each runtime')
    p.add_argument('--source-reference', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    stop_ids = {tokenizer.token_to_id(t) for t in ['<|im_end|>', '<|endoftext|>']}
    stop_ids.discard(None)
    questions = {r['name']: r['question'] for r in json.loads(a.cases.read_text())}
    oracle = {}
    if a.source_reference:
        oracle = {r['case']: r['tokens'] for r in json.loads(a.source_reference.read_text())['results']}
    result = []
    for item in a.report:
        label, filename = item.split('=', 1)
        report = json.loads(Path(filename).read_text())
        if not report.get('complete'):
            raise RuntimeError('Incomplete benchmark report: '+filename)
        for r in report['runs']:
            if r['warmup']:
                continue
            ids = r['tokens']
            stops = [i for i, token in enumerate(ids) if token in stop_ids]
            first = min(stops) if stops else len(ids)
            row = {'backend': r.get('name', label), 'case': r['case'], 'question': questions[r['case']],
                   'text': tokenizer.decode(ids[:first], skip_special_tokens=False),
                   'eos_seen': bool(stops), 'output_limit': len(ids), 'tokens': ids}
            if r['case'] in oracle:
                ref = oracle[r['case']]
                row['source_oracle_prefix_tokens_equal'] = ids[:len(ref)] == ref
            result.append(row)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'answers': len(result), 'output': str(a.output)}))


if __name__ == '__main__':
    main()
