"""Read unpacked Afterbirth+ resources; generated JSON belongs under build/isaac/."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import struct
import xml.etree.ElementTree as ET


def number(value):
    """Convert complete numeric strings, not booleans, lists, or special floats."""
    try:
        return int(value)
    except ValueError:
        try:
            result = float(value)
        except ValueError:
            return value
        return result if math.isfinite(result) else value


def xml_dict(element):
    # Ordered children retain repeated tags; attributes never collide with metadata.
    result = {
        'tag': element.tag,
        'attributes': {key: number(value) for key, value in element.attrib.items()},
        'children': [xml_dict(child) for child in element],
    }
    if element.text and element.text.strip():
        result['text'] = element.text
    if element.tail and element.tail.strip():
        result['tail'] = element.tail
    return result


def rooms(path):
    data = path.read_bytes()
    offset = 0

    def unpack(fmt):
        nonlocal offset
        fmt = '<' + fmt
        values = struct.unpack_from(fmt, data, offset)
        offset += struct.calcsize(fmt)
        return values

    assert data[:4] == b'STB1', path
    offset = 4
    count, = unpack('I')
    result = []
    for _ in range(count):
        kind, variant, subtype, difficulty, name_len = unpack('IIIBH')
        name = data[offset:offset + name_len].decode('utf-8')
        offset += name_len
        weight, width, height, shape, door_count, stack_count = unpack('fBBBBH')
        doors = [unpack('hhB') for _ in range(door_count)]
        stacks = []
        for _ in range(stack_count):
            x, y, size = unpack('hhB')
            stacks.append((x, y, [unpack('HHHf') for _ in range(size)]))
        result.append({
            'type': kind, 'variant': variant, 'subtype': subtype,
            'difficulty': difficulty, 'name': name, 'weight': weight,
            'width': width, 'height': height, 'shape': shape,
            'doors': doors, 'stacks': stacks,
        })
    assert offset == len(data), (path, offset, len(data))
    return result


def anm2(path):
    # Animations stay in file order (the game's lookups take the first name match);
    # triggers keep their raw (EventId, AtFrame) records.
    root = ET.parse(path).getroot()
    events = {int(e.attrib['Id']): e.attrib['Name']
        for e in root.findall('Content/Events/Event')}
    nulls = {int(e.attrib['Id']): e.attrib['Name']
        for e in root.findall('Content/Nulls/Null')}
    animations = root.find('Animations')
    result = []
    for animation in animations.findall('Animation'):
        # null_keys: the frame keys (XPosition and YPosition as text, Delay, Visible) of each
        # null with frames here; ANM2::GetNullFrame returns the key the animation's position
        # is in, NULL for an absent or empty null
        null_keys = []
        for n in animation.findall('NullAnimations/NullAnimation'):
            keys = [(f.attrib['XPosition'], f.attrib['YPosition'], int(f.attrib['Delay']),
                f.attrib.get('Visible', 'true').lower() == 'true') for f in n.findall('Frame')]
            if keys:
                null_keys.append((int(n.attrib['NullId']), keys))
        # frames: every visual layer's frame keys (the geometry ANM2::GetTexel reads)
        frames = []
        for layer in animation.findall('LayerAnimations/LayerAnimation'):
            for f in layer.findall('Frame'):
                frames.append((layer.attrib['LayerId'], {k: f.attrib.get(k) for k in
                    ('XPosition', 'YPosition', 'XPivot', 'YPivot', 'XCrop', 'YCrop',
                        'Width', 'Height', 'XScale', 'YScale', 'Delay', 'Visible',
                        'AlphaTint', 'Rotation', 'Interpolated')}))
        result.append({
            'frames': frames,
            'name': animation.attrib['Name'],
            'frame_num': int(animation.attrib.get('FrameNum', 0)),
            'loop': animation.attrib.get('Loop', 'false').lower() == 'true',
            'triggers': [(int(t.attrib['EventId']), int(t.attrib['AtFrame']))
                for t in animation.findall('Triggers/Trigger')],
            'layers': len(animation.findall('LayerAnimations/LayerAnimation')),
            'nulls': len(animation.findall('NullAnimations/NullAnimation')),
            'null_keys': null_keys,
        })
    return {
        'fps': number(root.find('Info').attrib['Fps']),
        'default_animation': animations.attrib['DefaultAnimation'],
        'sheets': [s.attrib['Path'] for s in root.findall('Content/Spritesheets/Spritesheet')],
        'animations': result, 'events': events, 'nulls': nulls,
    }


def anm2_all(res_dir):
    gfx = Path(res_dir) / 'gfx'
    result = {}
    for path in sorted(gfx.rglob('*')):
        if path.is_file() and path.suffix.lower() == '.anm2':
            key = path.relative_to(gfx).as_posix().lower()
            assert key not in result, path
            result[key] = anm2(path)
    return result


def load(res_dir):
    res_dir = Path(res_dir)
    result = {'rooms': {p.stem: rooms(p) for p in sorted((res_dir / 'rooms').glob('*.stb'))}}
    entities = ET.parse(res_dir / 'entities2.xml').getroot().iter('entity')
    result['entities'] = []
    attributes = set()
    # Entity attributes cover identity, anm2/bestiary, HP, collision, boss/champion,
    # shadow, reroll, and door behavior; entity_attributes is the exact observed set.
    for entity in entities:
        attributes.update(entity.attrib)
        result['entities'].append({
            **{key: number(value) for key, value in entity.attrib.items()},
            'children': [xml_dict(child) for child in entity],
        })
    result['entity_attributes'] = sorted(attributes)
    for section in ('items', 'itempools', 'stages', 'players', 'pocketitems',
        'bosscolors', 'minibosses', 'ambush', 'challenges', 'curses',
        'achievements', 'costumes', 'backdrops'):
        filename = 'costumes2' if section == 'costumes' else section
        path = res_dir / (filename + '.xml')
        if section == 'ambush':
            # Three sibling roots (ambushRoom, bossAmbushRoom, bossrush) need a wrapper.
            root = ET.fromstring('<ambush>' + path.read_text() + '</ambush>')
        else:
            root = ET.parse(path).getroot()
        result[section] = xml_dict(root)
    result['anm2'] = anm2_all(res_dir)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('res_dir', type=Path)
    parser.add_argument('--summary', action='store_true')
    parser.add_argument('--json', type=Path, metavar='OUT_DIR')
    args = parser.parse_args()
    data = load(args.res_dir)
    if args.summary:
        for section, value in data.items():
            if section == 'entity_attributes':
                continue
            if section == 'rooms':
                count = sum(map(len, value.values()))
            elif isinstance(value, dict) and 'children' in value:
                count = len(value['children'])
            else:
                count = len(value)
            print(f'{section}: {count}')
        print('entity attributes:', ', '.join(data['entity_attributes']))
        kinds = Counter(item['tag'] for item in data['items']['children'])
        print('item kinds:', dict(sorted(kinds.items())))
        for kind in sorted(kinds):
            attributes = set().union(*(item['attributes']
                for item in data['items']['children'] if item['tag'] == kind))
            print(f'  {kind} attributes:', ', '.join(sorted(attributes)))
        print('itempools:')
        for pool in data['itempools']['children']:
            print(f"  {pool['attributes']['Name']}: {len(pool['children'])}")
        print('rooms by STB (type and shape counts):')
        for stem, entries in data['rooms'].items():
            kinds = Counter(room['type'] for room in entries)
            shapes = Counter(room['shape'] for room in entries)
            print(f'  {stem}: {len(entries)}; types={dict(sorted(kinds.items()))}; '
                f'shapes={dict(sorted(shapes.items()))}')
        print('anm2 fps:', dict(sorted(Counter(a['fps'] for a in data['anm2'].values()).items())))
        resolved = 0
        unresolved = []
        exact = 0
        real_paths = {p.relative_to(args.res_dir / 'gfx').as_posix()
            for p in (args.res_dir / 'gfx').rglob('*')
            if p.is_file() and p.suffix.lower() == '.anm2'}
        for entity in data['entities']:
            path = entity.get('anm2path', '').replace('\\', '/')
            if path.lower() in data['anm2']:
                resolved += 1
                exact += path in real_paths
            else:
                unresolved.append(entity)
        print(f'entity anm2 references: {resolved} resolved ({exact} exact case, '
            f'{resolved - exact} case-normalized), {len(unresolved)} unresolved')
        for entity in unresolved:
            print('  unresolved:', json.dumps({key: entity.get(key)
                for key in ('id', 'variant', 'subtype', 'name', 'anm2path')}))
    if args.json:
        args.json.mkdir(parents=True, exist_ok=True)
        for section, value in data.items():
            if section == 'entity_attributes':
                continue
            path = args.json / (section + '.json')
            path.write_text(json.dumps(value, ensure_ascii=False, separators=(',', ':'),
                allow_nan=False) + '\n', encoding='utf-8')
            print(f'{path}: {path.stat().st_size} bytes')
