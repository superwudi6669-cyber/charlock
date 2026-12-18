"""Run CharLock punctuation editing on a UTF-8 text file."""

import argparse
from pathlib import Path

from .constraints import CharLockConfig
from .inference import rewrite
from .pipeline import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    command = commands.add_parser('rewrite')
    command.add_argument('source', type=Path)
    command.add_argument('--output', type=Path, required=True)
    command.add_argument('--adapter', help='Optional local adapter directory or Hugging Face repo ID')
    command.add_argument('--base-model', default=CharLockConfig.base_model)
    command.add_argument('--revision', default=CharLockConfig.revision)
    command.add_argument('--device', default='auto')
    command.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    audit_path = args.output.with_suffix('.audit.json')
    if args.source.resolve() in (args.output.resolve(), audit_path.resolve()):
        parser.error('The output and audit paths must differ from the input path')
    if args.output.resolve() == audit_path.resolve():
        parser.error('The output and audit paths must differ')

    text, audit = rewrite(args.source.read_bytes().decode('utf-8'), adapter=args.adapter,
                          base_model=args.base_model, revision=args.revision,
                          device=args.device, offline=args.offline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(text.encode('utf-8'))
    write_json(audit_path, audit)
    return int(bool(audit['fallback']))


if __name__ == '__main__':
    raise SystemExit(main())
