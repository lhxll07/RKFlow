"""Create exact-length, distinct Qwen3.5 chat token inputs for RKLLM timing.
Requires tokenizers only on the machine preparing the inputs, not on the board.
"""
import argparse
import json
from pathlib import Path
from tokenizers import Tokenizer

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--lengths',default='32,64,96')
    parser.add_argument('--variants',type=int,choices=[1,2],default=2)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    tokenizer=Tokenizer.from_file(str(args.model/'tokenizer.json'))
    encode=lambda text:tokenizer.encode(text,add_special_tokens=False).ids
    prefix=encode('<|im_start|>user\n')
    suffix=encode('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    assert prefix==[248045,846,198],prefix
    assert suffix==[248046,198,248045,74455,198,248068,271,248069,271],suffix
    questions=['苹果是什么？','橘子是什么？']
    background=['下面讨论水果与日常饮食。水果包含水分和多种营养。',
                '这段资料介绍植物和果实。人们可以在市场购买不同水果。']
    rows=[];metadata=[]
    lengths=[int(value) for value in args.lengths.split(',')]
    for length in lengths:
        for variant in range(args.variants):
            question=encode(questions[variant])
            budget=length-len(prefix)-len(suffix)-len(question)
            if budget<0:raise ValueError('Input length is too short')
            repetitions=32
            fill=encode(background[variant]*repetitions)
            while len(fill)<budget:
                repetitions*=2
                fill=encode(background[variant]*repetitions)
            ids=prefix+fill[:budget]+question+suffix
            assert len(ids)==length
            name=f'input{length}_variant{variant}'
            rows.append(name+'\t'+','.join(map(str,ids)))
            metadata.append({'name':name,'input_tokens':length,'token_ids':ids,
                             'decoded_input':tokenizer.decode(ids,skip_special_tokens=False)})
    args.output.write_text('\n'.join(rows)+'\n')
    args.output.with_suffix('.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'cases':len(rows),'input_lengths':lengths,'output':str(args.output)}))

if __name__=='__main__':main()
