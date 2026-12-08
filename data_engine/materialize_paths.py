#!/usr/bin/env python3
"""Materialize absolute image paths from a portable VisionFoundry data root."""

import argparse
import json
from pathlib import Path


def anchor(value, root):
    if isinstance(value, str) and value.startswith(('data/', 'exp/', 'LMUData/')):
        return str(root / value)
    if isinstance(value, list):
        return [anchor(item, root) for item in value]
    if isinstance(value, dict):
        return {key: anchor(item, root) for key, item in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    args = parser.parse_args()
    if args.source.resolve() == args.output.resolve():
        parser.error('output must be different from source')

    def convert(value):
        return anchor(value, args.data_root.resolve())

    if args.source.suffix == '.parquet':
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pq.read_table(args.source)
        pq.write_table(pa.Table.from_pylist(convert(table.to_pylist()), schema=table.schema), args.output)
    elif args.source.suffix == '.jsonl':
        with args.source.open(encoding='utf-8') as src, args.output.open('w', encoding='utf-8') as out:
            for line in src:
                if line.strip():
                    out.write(json.dumps(convert(json.loads(line)), ensure_ascii=False) + '\n')
    else:
        rows = convert(json.loads(args.source.read_text(encoding='utf-8')))
        args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
