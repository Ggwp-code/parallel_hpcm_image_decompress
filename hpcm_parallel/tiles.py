"""Tile grid and the tiled container: MAGIC, BE uint32 H, W, tile, n, n BE uint64 lengths, tile files."""

import struct

from hpcm_bench.bitstream import unpack_bitstream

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
        for t in tiles:
            unpack_bitstream(t, checkpoint_sha256)
    return {'height': height, 'width': width, 'tile': tile, 'tiles': tiles}
