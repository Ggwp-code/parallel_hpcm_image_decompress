"""Research-only two-stream container for a 64-stride scale hyperprior.

This has its own magic and geometry; it never relaxes HPCMB001 validation.
"""
import hashlib
import struct

HEADER = struct.Struct('>8s6I2Q32s32s')
MAGIC = b'LICR0001'


def _geometry(original, padded, shape):
    h, w = original
    ph, pw = padded
    if (h < 1 or w < 1 or ph != (h + 63) // 64 * 64
            or pw != (w + 63) // 64 * 64 or tuple(shape) != (ph // 64, pw // 64)):
        raise ValueError('Invalid scale-hyperprior geometry')


def pack(strings, original_hw, padded_hw, shape, checkpoint_sha256):
    _geometry(original_hw, padded_hw, shape)
    if len(strings) != 2 or any(not isinstance(x, bytes) or not x for x in strings):
        raise ValueError('Two nonempty native entropy streams required')
    digest = bytes.fromhex(checkpoint_sha256)
    if len(digest) != 32:
        raise ValueError('Invalid checkpoint digest')
    main, hyper = strings
    prefix = HEADER.pack(MAGIC, *original_hw, *padded_hw, *shape,
                         len(main), len(hyper), digest, bytes(32))[:-32]
    return prefix + hashlib.sha256(prefix + main + hyper).digest() + main + hyper


def unpack(blob, checkpoint_sha256):
    if len(blob) < HEADER.size:
        raise ValueError('Truncated research container')
    magic, h, w, ph, pw, zh, zw, a, b, digest, checksum = HEADER.unpack_from(blob)
    if magic != MAGIC or digest.hex() != checkpoint_sha256:
        raise ValueError('Research container model or version mismatch')
    _geometry((h, w), (ph, pw), (zh, zw))
    if not a or not b or len(blob) != HEADER.size + a + b:
        raise ValueError('Truncated payload or trailing bytes')
    if hashlib.sha256(blob[:HEADER.size - 32] + blob[HEADER.size:]).digest() != checksum:
        raise ValueError('Research container integrity failure')
    split = HEADER.size + a
    return {'strings': [blob[HEADER.size:split], blob[split:]],
            'original_hw': (h, w), 'padded_hw': (ph, pw), 'shape': (zh, zw)}
