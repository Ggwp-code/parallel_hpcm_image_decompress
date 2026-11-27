"""Tile grid and the tiled container: MAGIC, BE uint32 H, W, tile, n, n BE uint64 lengths, tile files."""

import struct

import torch

from hpcm_bench.baseline import pad_image
from hpcm_bench.bitstream import pack_bitstream, unpack_bitstream

MAGIC = b'HPCMT001'
_HEAD = struct.Struct('>8s4I')


def tile_grid(height, width, tile):
    return [(top, left, min(tile, height - top), min(tile, width - left))
            for top in range(0, height, tile) for left in range(0, width, tile)]


def _count(height, width, tile):
    return -(-height // tile) * -(-width // tile)


def pack_tiled(height, width, tile, tiles):
    if len(tiles) != _count(height, width, tile):
        raise ValueError('Tile count does not match the grid')
    return (_HEAD.pack(MAGIC, height, width, tile, len(tiles)) +
            struct.pack(f'>{len(tiles)}Q', *map(len, tiles)) + b''.join(tiles))


def unpack_tiled(blob, checkpoint_sha256):
    if len(blob) < _HEAD.size:
        raise ValueError('Truncated tiled header')
    magic, height, width, tile, n = _HEAD.unpack_from(blob)
    if magic != MAGIC:
        raise ValueError('Unsupported tiled file version')
    if height < 1 or width < 1 or tile < 1 or n != _count(height, width, tile):
        raise ValueError('Tile count does not match the grid')
    start = _HEAD.size + 8 * n
    if len(blob) < start:
        raise ValueError('Truncated tile length table')
    lengths = struct.unpack_from(f'>{n}Q', blob, _HEAD.size)
    if min(lengths) < 1 or start + sum(lengths) != len(blob):
        raise ValueError('Tile lengths do not match the file size')
    tiles, pos = [], start
    for length in lengths:
        tiles.append(blob[pos:pos + length])
        pos += length
    if checkpoint_sha256 is not None:
        for t, (_, _, h, w) in zip(tiles, tile_grid(height, width, tile)):
            if unpack_bitstream(t, checkpoint_sha256)['original_hw'] != (h, w):
                raise ValueError('Tile size does not match its grid cell')
    return {'height': height, 'width': width, 'tile': tile, 'tiles': tiles}


def encode_tiled(session, image, tile):
    from hpcm_codec.session import _operation
    height, width = image.shape[-2:]
    blobs = []
    for top, left, h, w in tile_grid(height, width, tile):
        with _operation(), torch.inference_mode():
            crop = image[..., top:top + h, left:left + w]
            padded = pad_image(crop)
            encoded = session.model.compress(padded)
            blobs.append(pack_bitstream(encoded, crop.shape[-2:], padded.shape[-2:], session.checkpoint_sha256))
    return pack_tiled(height, width, tile, blobs)


def decode_tiled(decoder, blob, *, lockstep=0, audit=False, timeline=None):
    from hpcm_parallel.scheduler import decode_lockstep
    session = decoder.session
    parsed = unpack_tiled(blob, session.checkpoint_sha256)
    height, width, tiles = parsed['height'], parsed['width'], parsed['tiles']
    if lockstep > 0:
        results = decode_lockstep(session, tiles, lockstep, audit=audit, timeline=timeline)
    else:
        results = decoder.decode_all(tiles, audit=audit, timeline=timeline)
    out = None
    for (top, left, h, w), result in zip(tile_grid(height, width, parsed['tile']), results):
        if result.get('error') is not None:
            raise RuntimeError(f"Tile at ({top}, {left}) failed to decode: {result['error']}")
        piece = result['image']
        if tuple(piece.shape[-2:]) != (h, w):
            raise ValueError('Decoded tile size does not match its grid cell')
        if out is None:
            out = piece.new_zeros(piece.shape[:-2] + (height, width))
        out[..., top:top + h, left:left + w] = piece
    return {'image': out, 'tiles': results}
