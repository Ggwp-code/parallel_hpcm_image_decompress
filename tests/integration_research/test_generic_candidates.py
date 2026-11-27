"""Generic runtime candidates on real saved Kodak files: validity is audited, never assumed.

Run with the research interpreter; a missing CUDA, checkpoint, CompressAI or Torch-TensorRT fails:
  .runtime/research-venv/bin/python -m unittest discover -s tests/integration_research -v
"""
import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch_tensorrt  # noqa: F401  absent package fails here rather than skipping

from hpcm_research.compressai_codec import CompressaiSession
from hpcm_research.session import ResearchHpcmSession
from hpcm_research.variants import CANDIDATES, Candidate, audit, entropy_difference

ROOT = Path(__file__).resolve().parents[2]
ENTROPY = {'hpcm': ('latents',), 'compressai': ('hyper', 'indexes', 'symbols', 'latents')}


class Scaled(torch.nn.Module):
    """Fault injection inside a real decode: the entropy network's output really changes."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, value):
        return self.module(value) * 1.01


class GenericCandidateTests(unittest.TestCase):
    def check(self, names):
        items = json.loads((ROOT / 'docs/kodak-manifest.json').read_text())['images']
        self.assertEqual([item['id'] for item in items], list(range(1, 25)))
        for family, session in (('hpcm', ResearchHpcmSession('hpcm-base-mse-0.0067')),
                                ('compressai', CompressaiSession('compressai-hyperprior-mse-1'))):
            with tempfile.TemporaryDirectory() as directory:
                files = []
                for item in items:
                    saved = Path(directory) / f"kodim{item['id']}.{family}"
                    session.encode_file(ROOT / item['path'], saved)
                    blob = saved.read_bytes()
                    files.append((item['path'], blob, session.decode(blob, backend='upstream', audit=True)
                                  if family == 'hpcm' else session.decode(blob, audit=True)))
            for name in [*names, 'injected h_s fault']:
                torch._dynamo.reset()  # each compiled candidate gets its own dynamo cache and recompile budget
                if name == 'injected h_s fault':
                    candidate = Candidate(session, 'eager-g_s-tf32')
                    candidate.replacements = {'h_s': Scaled(session.model.h_s)}
                elif CANDIDATES[name][2] == 'entrypoint' and family == 'compressai':
                    with self.assertRaisesRegex(ValueError, 'entrypoint'):
                        Candidate(session, name)
                    continue
                else:
                    candidate = Candidate(session, name)
                for path, blob, expected in files:
                    with self.subTest(family=family, candidate=name, image=path):
                        record, audited = audit(candidate, blob, expected.evidence)
                        # A failed decode's diagnostic rerun may add fallbacks after the record was taken.
                        self.assertLessEqual(record['eager_fallbacks'], len(candidate.eager_fallbacks))
                        if name == 'injected h_s fault':
                            self.assertFalse(record['valid'], record)
                        elif CANDIDATES[name][2] == 'g_s':  # terminal-only: the dependency argument predicts validity
                            self.assertTrue(record['valid'], record)
                        if not record['valid']:
                            self.assertTrue(record['difference'] or record['error'] or record['eager_fallbacks'], record)
                            continue
                        # A frame dynamo ran eagerly is not the compiled candidate.
                        self.assertEqual(candidate.eager_fallbacks, [])
                        # Independent of the classifier: every entropy decision and the latents are equal.
                        if family == 'hpcm':
                            self.assertEqual(len(audited.evidence['steps']), 12)
                            for left, right in zip(expected.evidence['steps'], audited.evidence['steps']):
                                for original, other in zip(left, right):
                                    self.assertTrue(torch.equal(original, other))
                        for key in ENTROPY[family]:
                            self.assertTrue(torch.equal(expected.evidence[key], audited.evidence[key]), key)
                        self.assertTrue(torch.isfinite(audited.image).all())
                        self.assertTrue(torch.equal(candidate.decode(blob).image, audited.image))
                if name == 'compile-entrypoint':
                    # Real detector check: the 12 entropy steps reuse helpers with 12 static shapes, more than
                    # dynamo's cache_size_limit (8), so the compiled entrypoint must be seen falling back.
                    self.assertTrue(candidate.eager_fallbacks)
                # The candidate restored the session's own modules.
                _, blob, expected = files[0]
                restored = session.decode(blob, audit=True)
                self.assertIsNone(entropy_difference(expected.evidence, restored.evidence))
                self.assertTrue(torch.equal(restored.image, expected.image))
                del candidate
            del session, files
            torch._dynamo.reset()
            torch.cuda.empty_cache()

    def test_eager_channels_last_and_compile_candidates_are_audited_on_full_kodak(self):
        self.check([name for name, (_, method, _, _) in CANDIDATES.items() if method != 'tensorrt'])

    def test_tensorrt_candidates_are_audited_on_full_kodak(self):
        # One clear failure first if TensorRT cannot build at all: on glibc >= 2.41 TensorRT 10.3's builder
        # library needs an executable stack (results/research-environment-20261120-tensorrt/execstack-note.md).
        session = ResearchHpcmSession('hpcm-base-mse-0.0067')
        with tempfile.TemporaryDirectory() as directory:
            saved = Path(directory) / 'kodim01.hpcm'
            session.encode_file(ROOT / 'data/kodak/kodim01.png', saved)
            blob = saved.read_bytes()
            record, _ = audit(Candidate(session, 'tensorrt-g_s-fp32'), blob, session.decode(blob, backend='upstream', audit=True).evidence)
        self.assertTrue(record['valid'], f'TensorRT g_s build or decode failed: {record}')
        del session
        self.check([name for name, (_, method, _, _) in CANDIDATES.items() if method == 'tensorrt'])
