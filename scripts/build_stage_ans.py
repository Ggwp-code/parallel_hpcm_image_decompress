"""Build the separate research decoder; never touch upstream native binaries."""

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / '.runtime/stage-ans'
temporary = ROOT / '.runtime/stage-ans-build'
output.mkdir(parents=True, exist_ok=True)
temporary.mkdir(parents=True, exist_ok=True)
flags = ['-O3', '-std=c++17', '-fopenmp']
os.chdir(temporary)
setup(name='hpcm-stage-ans', version='0.1',
      ext_modules=[Pybind11Extension('stage_ans', [str(ROOT / 'native/stage_ans.cpp')],
                                    extra_compile_args=flags, extra_link_args=['-fopenmp'])],
      cmdclass={'build_ext': build_ext},
      script_args=['build_ext', '--build-lib', str(output), '--build-temp', str(temporary)])
binary = next(output.glob('stage_ans*.so'))
record = {'source_sha256': hashlib.sha256((ROOT / 'native/stage_ans.cpp').read_bytes()).hexdigest(),
          'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(), 'binary': str(binary),
          'python': platform.python_version(), 'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0],
          'extra_compile_args': flags, 'link_args': ['-fopenmp']}
(output / 'build.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
