"""Ordinary file-to-file command line interface; no benchmark assets required."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog='hpcm-codec', description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for command in ['encode', 'decode']:
        child = commands.add_parser(command)
        child.add_argument('input', type=Path)
        child.add_argument('output', type=Path)
        child.add_argument('--backend', choices=['upstream', 'native-serial', 'native-overlap'], default='native-overlap')
        for option in ['checkpoint', 'upstream', 'native', 'stage-native']:
            child.add_argument('--' + option, type=Path)
    args = parser.parse_args()
    from .session import CodecPaths, CodecSession
    from dataclasses import replace
    paths = replace(CodecPaths(), **{name: getattr(args, name) for name in ['checkpoint', 'upstream', 'native', 'stage_native'] if getattr(args, name) is not None})
    try:
        session = CodecSession(paths, args.backend)
        result = session.encode_file(args.input, args.output) if args.command == 'encode' else session.decode_file(args.input, args.output)
        result['setup_ms'] = session.setup_ms
        result['table_preparation_ms'] = session.table_preparation_ms
        print(json.dumps(result))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f'hpcm-codec: {error}\n')


if __name__ == '__main__':
    main()
