#!/usr/bin/env python3
"""Export the world viewer's visual cache into a new staging/cache directory."""

import argparse
import bz2
import gzip
from itertools import accumulate
import mmap
from pathlib import Path
import struct
import zlib


# world_cache_open: frames, skeletons, definitions, interfaces, terrain, models,
# sprites, textures, Maya animations and gameval names. Never scan spare sectors.
INDEXES = (0, 1, 2, 3, 5, 7, 8, 9, 22, 24)
GROUPS = {
    2: {1, 3, 4, 6, 9, 10, 12, 13, 14, 35},  # floors, kits, locs, NPCs, items, sequences, effects, varbits, areas
    3: {12, 217, 219, 231, 465},  # world_render_iface.h: bank, dialogue and exchange
    24: {6, 7},  # object and animation names
}
REFERENCE = 255
SECTOR = 520
HEADERS = (struct.Struct('>HH3sB'), struct.Struct('>IH3sB'))


def read_group(data, entries, index, group):
    entry = group * 6
    size = int.from_bytes(entries[entry:entry + 3], 'big')
    sector = int.from_bytes(entries[entry + 3:entry + 6], 'big')
    if entry + 6 > len(entries) or not size:
        raise ValueError(f'missing index {index} group {group}')
    header = HEADERS[group > 65535]
    payload = bytearray()
    for chunk, pos in enumerate(range(0, size, SECTOR - header.size)):
        offset = sector * SECTOR
        start = offset + header.size
        end = start + min(size - pos, SECTOR - header.size)
        if not sector or end > len(data):
            raise ValueError(f'truncated index {index} group {group} chunk {chunk}')
        owner, part, link, archive = header.unpack_from(data, offset)
        if (owner, part, archive) != (group, chunk, index):
            raise ValueError(f'invalid sector {sector} for index {index} group {group} chunk {chunk}')
        payload.extend(data[start:end])
        sector = int.from_bytes(link, 'big')
    if sector:
        raise ValueError(f'overlong chain for index {index} group {group}')
    return payload


def groups(reference):
    # The v1 source uses protocol 7 with lengths and optional name hashes.
    codec, packed, size = struct.unpack_from('>BII', reference)
    if packed != len(reference) - 9 or codec not in (1, 2):
        raise ValueError('unsupported reference container')
    table = bz2.decompress(b'BZh1' + reference[9:]) if codec == 1 else gzip.decompress(reference[9:])
    if len(table) != size or table[0] != 7 or table[5] not in (4, 5):
        raise ValueError('unsupported reference table')
    pos = 6

    def smart():
        nonlocal pos
        width = 4 if table[pos] & 128 else 2
        pos += width
        return int.from_bytes(table[pos - width:pos], 'big') & 0x7fffffff

    count = smart()
    if not count or count > len(table) // 18:
        raise ValueError(f'invalid group count: {count}')
    ids = list(accumulate(smart() for _ in range(count)))
    if table[5] & 1:
        pos += count * 4
    for slot, group in enumerate(ids):
        if slot and group <= ids[slot - 1]:
            raise ValueError(f'duplicate group: {group}')
        crc, = struct.unpack_from('>I', table, pos + slot * 4)
        length, = struct.unpack_from('>I', table, pos + count * 4 + slot * 8)
        revision, = struct.unpack_from('>I', table, pos + count * 12 + slot * 4)
        yield group, crc, length, revision


def write_group(out, entries, index, group, payload):
    sector = out.tell() // SECTOR
    entries.seek(group * 6)
    entries.write(len(payload).to_bytes(3, 'big') + sector.to_bytes(3, 'big'))
    header = HEADERS[group > 65535]
    step = SECTOR - header.size
    payload = memoryview(payload)
    for chunk, pos in enumerate(range(0, len(payload), step)):
        link = sector + chunk + 1 if pos + step < len(payload) else 0
        out.write(header.pack(group, chunk, link.to_bytes(3, 'big'), index))
        out.write(payload[pos:pos + step])
    out.write(bytes(-len(payload) % step))


def export(source, dest):
    dest.mkdir()
    refs = (source / 'main_file_cache.idx255').read_bytes()
    with (source / 'main_file_cache.dat2').open('rb') as raw, \
            mmap.mmap(raw.fileno(), 0, access=mmap.ACCESS_READ) as mapped, memoryview(mapped) as data, \
            (dest / 'main_file_cache.dat2').open('xb') as out, \
            (dest / 'main_file_cache.idx255').open('xb') as selected:
        out.write(bytes(SECTOR))
        for index in INDEXES:
            # Keep each selected reference byte-for-byte: world.bin fingerprints 2, 5 and 24.
            reference = read_group(data, refs, REFERENCE, index)
            write_group(out, selected, REFERENCE, index, reference)
            name = f'main_file_cache.idx{index}'
            entries = (source / name).read_bytes()
            required = GROUPS.get(index)
            count = 0
            with (dest / name).open('xb') as target:
                for group, crc, size, revision in groups(reference):
                    if required is not None and group not in required:
                        continue
                    payload = read_group(data, entries, index, group)
                    trailer = payload[size:]
                    if (len(trailer) not in (2, 4) or int.from_bytes(trailer, 'big') != revision
                            or zlib.crc32(memoryview(payload)[:size]) != crc):
                        raise ValueError(f'bad revision or CRC for index {index} group {group}')
                    write_group(out, target, index, group, payload)
                    count += 1
            if required is not None and count != len(required):
                raise ValueError(f'missing viewer groups in index {index}')
            print(f'index {index}: {count} groups')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('dest', type=Path, help='new output directory')
    args = parser.parse_args()
    export(args.source, args.dest)
