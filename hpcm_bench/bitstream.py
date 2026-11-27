"""Versioned research files for unchanged HPCM-Base entropy payloads."""

import hashlib
import struct

HEADER = struct.Struct('>8s6I2Q32s32s')
MAGIC = b'HPCMB001'


def _geometry(original, padded, shape):
    h, w = original
    ph, pw = padded
    zh, zw = shape
    if (h < 1 or w < 1 or ph != ((h + 255) // 256) * 256 or
            pw != ((w + 255) // 256) * 256 or (zh, zw) != (ph // 64, pw // 64)):
        raise ValueError('Invalid HPCM image geometry')


def pack_bitstream(encoded, original_hw, padded_hw, checkpoint_sha256):
    original, padded, shape = tuple(original_hw), tuple(padded_hw), tuple(encoded['shape'])
    _geometry(original, padded, shape)
    if len(encoded['strings']) != 2:
        raise ValueError('HPCM requires two entropy payloads')
    main, hyper = encoded['strings']
    digest = bytes.fromhex(checkpoint_sha256)
    if len(digest) != 32 or not main or not hyper:
        raise ValueError('Invalid checkpoint digest or empty entropy payload')
    prefix = HEADER.pack(MAGIC, *original, *padded, *shape, len(main), len(hyper), digest, bytes(32))[:-32]
    checksum = hashlib.sha256(prefix + main + hyper).digest()
    return prefix + checksum + main + hyper


def unpack_bitstream(blob, checkpoint_sha256):
    if len(blob) < HEADER.size:
        raise ValueError('Truncated HPCM header')
    magic, h, w, ph, pw, zh, zw, main_len, hyper_len, digest, checksum = HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError('Unsupported HPCM file version')
    if digest.hex() != checkpoint_sha256:
        raise ValueError('HPCM file checkpoint does not match the loaded model')
    _geometry((h, w), (ph, pw), (zh, zw))
    if not main_len or not hyper_len or HEADER.size + main_len + hyper_len != len(blob):
        raise ValueError('Truncated payload or trailing HPCM bytes')
    if hashlib.sha256(blob[:HEADER.size - 32] + blob[HEADER.size:]).digest() != checksum:
        raise ValueError('HPCM file integrity check failed')
    split = HEADER.size + main_len
    return {'strings': [blob[HEADER.size:split], blob[split:]], 'shape': (zh, zw),
            'original_hw': (h, w), 'padded_hw': (ph, pw)}
