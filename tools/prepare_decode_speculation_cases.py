"""Prepare small, explicitly non-representative Qwen chat speculation experiments."""

import argparse
import json
from pathlib import Path


def prepare(existing, output):
    metadata = output.with_suffix(".json")
    if output.exists() or metadata.exists():
        raise FileExistsError(output)
    rows = existing.read_text().splitlines()
    questions = {
        "general_cn": "请用约三百字解释四季形成的原因，以及南北半球季节为什么相反。不要列重复句子。",
        "code_python": "用Python实现一个LRUCache类，提供get和put方法，使用OrderedDict，并给出一个简短的调用示例。只输出代码。",
        "json_records": "只输出JSON数组，包含20个对象，每个对象有id、name、enabled三个字段。id从1到20，name依次为item_01到item_20，enabled都为true。不要省略。",
        "copy_positive_control": "逐字复制下面的全部文本，不要解释，也不要添加代码块：\n" +
                                 "\n".join(f"row_{index:02d}: temperature=24; pressure=1013; status=normal; active=true;"
                                           for index in range(1, 21)),
    }
    for name, question in questions.items():
        text = "<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        rows.append(name + "\ttext:" + text.replace("\\", "\\\\").replace("\n", "\\n"))
    output.write_text("\n".join(rows) + "\n")
    metadata.write_text(json.dumps({
        "representative_benchmark": False,
        "template": "Qwen no-thinking chat, explicit special tokens",
        "existing_token_cases": str(existing),
        "questions": questions,
        "positive_control": "copy_positive_control is intentionally copy-heavy; do not generalize its speedup",
    }, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("existing", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.existing, args.output)


if __name__ == "__main__":
    main()
