from __future__ import annotations

import importlib.util
import json
import math
import re
import traceback
import zipfile
from pathlib import Path

import pcbnew

import current
from common import ERROR, FAIL, PASS, WARN, Result, kicad_cli

HERE = Path(__file__).resolve().parent
to_mm, from_mm = pcbnew.ToMM, pcbnew.FromMM
COPPER_LAYERS = [pcbnew.F_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.B_Cu]
REFS_WITHOUT_LCSC = re.compile(r'^(H\d+|TP\d+|U3)$')
ACCEPTED_DRC_WARNINGS = [('silk_edge_clearance', 'U3')]
HAND_PLACED_REFS_TOUCHING_SILKSCREEN = ('R20', 'R21', 'R22', 'R26', 'F30', 'C21', 'C11', 'U1')
ACCEPTED_DRC_WARNINGS += [('silk_overlap', f'Reference field of {ref}') for ref in HAND_PLACED_REFS_TOUCHING_SILKSCREEN]
MOUNTING_HOLE_KEEPOUT_RADIUS_MM = 3.5
ANTENNA_KEEPOUT_NAME = 'ANTENNA_XIAO'

INPUT_CURRENT_A = 5.0
VALVE_CURRENT_A = 1.1
XIAO_5V_CURRENT_A = 1.0


def fab_module(ctx):
    spec = importlib.util.spec_from_file_location('fab_jlc', ctx.root / 'tools' / 'fab_jlc.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def erc(ctx):
    report = ctx.tmp / 'erc.json'
    kicad_cli('sch', 'erc', '--severity-all', '--format', 'json', '-o', report, ctx.schematic)
    violations = [v for sheet in json.loads(report.read_text())['sheets'] for v in sheet['violations']]
    errors = [v for v in violations if v['severity'] == 'error']
    results = [Result('erc.errors', 'Schematic ERC without errors', PASS if not errors else FAIL, str(len(errors)), '0',
                      '; '.join(v['description'] for v in errors[:5]))]
    warnings = [v for v in violations if v['severity'] != 'error']
    if warnings:
        results.append(Result('erc.warnings', 'ERC warnings', WARN, str(len(warnings)), '0',
                              '; '.join(sorted({v['type'] for v in warnings}))))
    return results


def drc(ctx):
    report = ctx.drc
    errors = [v for v in report['violations'] if v['severity'] == 'error']
    results = [
        Result('drc.errors', 'Board DRC without errors (with filled zones)', PASS if not errors else FAIL,
               str(len(errors)), '0', '; '.join(f"{v['type']}: {v['description']}" for v in errors[:5])),
        Result('drc.unconnected', 'Every connection routed', PASS if not report['unconnected_items'] else FAIL,
               str(len(report['unconnected_items'])), '0'),
        Result('drc.parity', 'Board = schematic (parity)', PASS if not report['schematic_parity'] else FAIL,
               str(len(report['schematic_parity'])), '0',
               '; '.join(p['description'] for p in report['schematic_parity'][:5])),
    ]
    unexpected = []
    for violation in report['violations']:
        if violation['severity'] == 'error':
            continue
        items = ' '.join(i['description'] for i in violation['items'])
        if not any(violation['type'] == kind and text in items for kind, text in ACCEPTED_DRC_WARNINGS):
            unexpected.append(f"{violation['type']}: {items[:80]}")
    results.append(Result('drc.warnings', 'DRC warnings not accepted', PASS if not unexpected else WARN,
                          str(len(unexpected)), '0',
                          '; '.join(unexpected[:5]) or f'accepted: {ACCEPTED_DRC_WARNINGS}'))
    return results


def assembly(ctx):
    missing_lcsc, wrong_attribute = [], []
    for footprint in ctx.board.GetFootprints():
        ref = footprint.GetReference()
        lcsc = footprint.GetFieldText('LCSC') if footprint.HasField('LCSC') else ''
        if not lcsc:
            if not REFS_WITHOUT_LCSC.match(ref):
                missing_lcsc.append(ref)
            continue
        pad_kinds = {p.GetAttribute() for p in footprint.Pads()}
        attributes = footprint.GetAttributes()
        if pcbnew.PAD_ATTRIB_PTH in pad_kinds:
            if not attributes & pcbnew.FP_THROUGH_HOLE:
                wrong_attribute.append(f'{ref} (THT)')
        elif not attributes & pcbnew.FP_SMD:
            wrong_attribute.append(f'{ref} (SMD)')
    return [
        Result('assembly.lcsc', 'Every part to assemble has an LCSC code', PASS if not missing_lcsc else FAIL,
               str(len(missing_lcsc)), '0', ', '.join(missing_lcsc)),
        Result('assembly.attribute', 'Correct SMD/THT attribute on every footprint',
               PASS if not wrong_attribute else FAIL, str(len(wrong_attribute)), '0',
               ('attribute missing on: ' + ', '.join(wrong_attribute)) if wrong_attribute else ''),
    ]


def bom_matches_schematic(ctx):
    differences = []
    components = ctx.components
    for footprint in ctx.board.GetFootprints():
        component = components.get(footprint.GetReference())
        if not component:
            continue
        board_lcsc = footprint.GetFieldText('LCSC') if footprint.HasField('LCSC') else ''
        if footprint.GetValue() != component.value or board_lcsc != component.fields.get('LCSC', ''):
            differences.append(f'{component.ref}: board {footprint.GetValue()}/{board_lcsc or "-"}, '
                               f'schematic {component.value}/{component.fields.get("LCSC") or "-"}')
    return [Result('bom.schematic', 'Board values and LCSC = schematic', PASS if not differences else FAIL,
                   str(len(differences)), '0',
                   '; '.join(differences[:5]) + (' -> update the board from the schematic (F8)' if differences else ''))]


def jlc_rotations(ctx):
    fab = fab_module(ctx)
    table = fab.jlc_rotation_table()
    codes = {f.GetFieldText('LCSC') for f in ctx.board.GetFootprints() if f.HasField('LCSC') and f.GetFieldText('LCSC')}
    codes.add(fab.XIAO_SOCKET['lcsc'])
    missing = sorted(c for c in codes if c not in table)
    unchecked = sorted(c for c in codes if c in table and not table[c].get('checked'))
    results = [Result('jlc.rotation', 'Every part has its JLC rotation correction', PASS if not missing else FAIL,
                      str(len(missing)), '0',
                      (f'add {missing} to tools/jlc_rotations.json after comparing with its EasyEDA footprint')
                      if missing else '')]
    if unchecked:
        results.append(Result('jlc.rotation_unchecked', 'Parts with an unchecked rotation', WARN, ', '.join(unchecked),
                              '-', 'review their JLC placement preview'))
    return results


def without_dates(text: str) -> str:
    timestamp = re.compile(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}')
    return '\n'.join(line for line in text.splitlines() if 'CreationDate' not in line and not timestamp.search(line))


def fabrication_up_to_date(ctx):
    fab = fab_module(ctx)
    committed = ctx.root / 'fabrication'
    regenerated = ctx.tmp / 'fab'
    regenerated.mkdir(exist_ok=True)
    rows = fab.bom_cpl_rows(ctx.filled_pcb)
    stale = []
    for name, (writer, selected) in fab.CSV_OUTPUTS.items():
        writer(rows, regenerated / name, selected)
        if not (committed / name).exists() or (committed / name).read_text() != (regenerated / name).read_text():
            stale.append(name)
    gerber_dir = regenerated / 'gerber'
    gerber_dir.mkdir(exist_ok=True)
    kicad_cli('pcb', 'export', 'gerbers', '--layers', fab.GERBER_LAYERS, '-o', str(gerber_dir) + '/', ctx.filled_pcb)
    kicad_cli('pcb', 'export', 'drill', '--format', 'excellon', '--excellon-units', 'mm', '--excellon-separate-th',
              '--generate-map', '--map-format', 'gerberx2', '-o', str(gerber_dir) + '/', ctx.filled_pcb)
    zip_path = committed / f'{fab.PROJECT}_{fab.VERSION}_gerbers_JLC.zip'
    if not zip_path.exists():
        stale.append(zip_path.name)
    else:
        with zipfile.ZipFile(zip_path) as archive:
            in_zip = {n: without_dates(archive.read(n).decode(errors='replace')) for n in archive.namelist()}
        fresh = {p.name: without_dates(p.read_text(errors='replace')) for p in gerber_dir.iterdir()}
        if in_zip != fresh:
            changed = sorted(n for n in set(in_zip) | set(fresh) if in_zip.get(n) != fresh.get(n))
            stale.append(f'{zip_path.name} ({", ".join(changed[:4])})')
    return [Result('fab.up_to_date', 'fabrication/ is up to date with the board', PASS if not stale else FAIL,
                   str(len(stale)), '0',
                   ('regenerate with: python3 tools/fab_jlc.py; changed: ' + '; '.join(stale)) if stale else '')]


def rule_areas(board):
    return [z for z in board.Zones() if z.GetIsRuleArea()]


def distance_to_nearest_zone_copper(filled_zones, center):
    nearest = 99.0
    for zone, layer in filled_zones:
        polygons = zone.GetFilledPolysList(layer)
        low, high = 0.0, 10.0
        if not polygons.Collide(center, int(from_mm(high))):
            continue
        for _ in range(20):
            middle = (low + high) / 2
            low, high = (low, middle) if polygons.Collide(center, int(from_mm(middle))) else (middle, high)
        nearest = min(nearest, high)
    return nearest


def mounting_holes(ctx):
    board = ctx.board
    results = []
    no_fill_areas = [z for z in rule_areas(board) if z.GetDoNotAllowZoneFills()]
    filled_zones = [(z, layer) for z in board.Zones() if not z.GetIsRuleArea() for layer in COPPER_LAYERS
                    if z.IsOnLayer(layer) and z.HasFilledPolysForLayer(layer)]
    holes = sorted((f for f in board.GetFootprints() if re.match(r'^H\d+$', f.GetReference())),
                   key=lambda f: f.GetReference())
    probe_radius = from_mm(MOUNTING_HOLE_KEEPOUT_RADIUS_MM - 0.05)
    for footprint in holes:
        center = footprint.GetPosition()
        ring = [pcbnew.VECTOR2I(int(center.x + probe_radius * math.cos(a)), int(center.y + probe_radius * math.sin(a)))
                for a in [i * math.pi / 8 for i in range(16)]]
        layers_without_area = [pcbnew.LayerName(layer) for layer in COPPER_LAYERS
                               if not any(z.IsOnLayer(layer) and all(z.Outline().Contains(p) for p in ring)
                                          for z in no_fill_areas)]
        nearest = distance_to_nearest_zone_copper(filled_zones, center)
        ok = not layers_without_area and nearest >= MOUNTING_HOLE_KEEPOUT_RADIUS_MM - 0.1
        ref = footprint.GetReference()
        results.append(Result(f'hole.{ref}', f'{ref}: {2 * MOUNTING_HOLE_KEEPOUT_RADIUS_MM:g} mm copper-free ring '
                                             'on all 4 layers',
                              PASS if ok else FAIL, f'zone copper {nearest:.2f} mm from the center',
                              f'>= {MOUNTING_HOLE_KEEPOUT_RADIUS_MM - 0.1:.1f} mm',
                              (f'rule area missing on {layers_without_area}' if layers_without_area else '')))
    return results


def antenna_keepout(ctx):
    board = ctx.board
    areas = [z for z in rule_areas(board) if z.GetZoneName() == ANTENNA_KEEPOUT_NAME]
    if not areas:
        return [Result('antenna.area', 'Copper-free area under the XIAO antenna', FAIL, 'missing', ANTENNA_KEEPOUT_NAME)]
    area = areas[0]
    uncovered_layers = [pcbnew.LayerName(layer) for layer in COPPER_LAYERS if not area.IsOnLayer(layer)]
    box = area.Outline().BBox()
    x0, y0, x1, y1 = to_mm(box.GetLeft()), to_mm(box.GetTop()), to_mm(box.GetRight()), to_mm(box.GetBottom())
    probes = []
    x = x0 + 0.25
    while x < x1:
        y = y0 + 0.25
        while y < y1:
            point = pcbnew.VECTOR2I(from_mm(x), from_mm(y))
            if area.Outline().Contains(point):
                probes.append(point)
            y += 0.5
        x += 0.5
    probes_with_copper, teardrops = 0, 0
    for zone in board.Zones():
        if zone.GetIsRuleArea():
            continue
        for layer in COPPER_LAYERS:
            if zone.IsOnLayer(layer) and area.IsOnLayer(layer) and zone.HasFilledPolysForLayer(layer):
                polygons = zone.GetFilledPolysList(layer)
                hits = sum(1 for p in probes if polygons.Contains(p))
                if zone.IsTeardropArea():
                    teardrops += hits > 0
                else:
                    probes_with_copper += hits
    ok = area.GetDoNotAllowZoneFills() and not uncovered_layers and probes_with_copper == 0
    detail = ((f'the area does not cover {uncovered_layers}. ' if uncovered_layers else '')
              + ('' if area.GetDoNotAllowZoneFills() else 'the area allows fills. ')
              + (f'{teardrops} track teardrops inside (allowed)' if teardrops else ''))
    return [Result('antenna.no_fill', 'No copper fill under the XIAO antenna (4 layers)', PASS if ok else FAIL,
                   f'{probes_with_copper} of {len(probes)} probe points with copper', '0', detail)]


def current_capacity(ctx):
    components, board = ctx.components, ctx.board

    def pads(ref, net):
        numbers = [p for p, n in components[ref].pins.items() if n == net]
        assert numbers, f'{ref} has no pins on {net}'
        return [('pad', ref, p) for p in numbers]

    paths = [
        ('chain J1->J10', '/VIN_RAW', pads('J1', '/VIN_RAW'), pads('J10', '/VIN_RAW'), INPUT_CURRENT_A,
         'whole chain <= 5 A (adapter)'),
        ('input J1->F1', '/VIN_RAW', pads('J1', '/VIN_RAW'), pads('F1', '/VIN_RAW'), INPUT_CURRENT_A, 'F1 is 5 A'),
        ('F1->Q1', '/VIN_F', pads('F1', '/VIN_F'), pads('Q1', '/VIN_F'), INPUT_CURRENT_A, 'F1 is 5 A'),
        ('Q1->+12V plane', '+12V', pads('Q1', '+12V'), ['zone'], INPUT_CURRENT_A, 'F1 is 5 A'),
        ('J1 GND->planes', 'GND', pads('J1', 'GND'), ['zone'], INPUT_CURRENT_A, 'board return'),
        ('J10 GND->planes', 'GND', pads('J10', 'GND'), ['zone'], INPUT_CURRENT_A, 'chain return'),
        ('5V_SYS L1->D3', '5V_SYS', pads('L1', '5V_SYS'), pads('D3', '5V_SYS'), XIAO_5V_CURRENT_A, 'XIAO < 0.5 A'),
        ('XIAO_5V D3->XIAO', '/XIAO_5V', pads('D3', '/XIAO_5V'), pads('U3', '/XIAO_5V'), XIAO_5V_CURRENT_A,
         'XIAO < 0.5 A'),
    ]
    for channel in range(1, 5):
        positive, negative = f'/V{channel}_POS', f'/V{channel}_NEG'
        terminal = next(r for r, c in components.items() if r.startswith('J') and positive in c.pins.values())
        ptc, mosfet = f'F{channel}0', f'Q{channel}0'
        paths += [
            (f'channel {channel}: +12V plane->{ptc}', '+12V', ['zone'], pads(ptc, '+12V'), VALVE_CURRENT_A,
             '1.1 A PTC'),
            (f'channel {channel}: {ptc}->{terminal}', positive, pads(ptc, positive), pads(terminal, positive),
             VALVE_CURRENT_A, '1.1 A PTC'),
            (f'channel {channel}: {terminal}->{mosfet}', negative, pads(terminal, negative), pads(mosfet, negative),
             VALVE_CURRENT_A, '1.1 A PTC'),
            (f'channel {channel}: {mosfet}->GND planes', 'GND', pads(mosfet, 'GND'), ['zone'], VALVE_CURRENT_A,
             '1.1 A PTC'),
        ]
    nets = {}
    results = []
    for name, net, sources, sinks, required, reason in paths:
        copper = nets.setdefault(net, current.CopperNet(board, net))
        capacity = copper.capacity(sources, sinks)
        value = 'plane' if capacity >= current.UNLIMITED / 2 else f'{capacity:.2f} A'
        results.append(Result(f'current.{name}', f'Current capacity {name}', PASS if capacity >= required else FAIL,
                              value, f'>= {required:g} A ({reason})',
                              '' if capacity >= required else 'widen the track or add vias at the narrowest section'))
    return results


def firmware_contract(ctx):
    contract = json.loads((HERE / 'data' / 'firmware_contract.json').read_text())
    components = ctx.components

    def readable(net):
        return '(unconnected)' if net.startswith('unconnected-') else net

    differences = []
    for ref, pins in contract['pins'].items():
        component = components.get(ref)
        if not component:
            differences.append(f'{ref} is not in the schematic')
            continue
        for number, expected in pins.items():
            actual = readable(component.pins.get(number, '(no pin)'))
            if actual != expected['net']:
                differences.append(f"{ref}.{number} ({expected['pin']}): expected {expected['net']}, found {actual}")
    net_by_pin_name = {(ref, pin['pin']): pin['net'] for ref, pins in contract['pins'].items() for pin in pins.values()}
    firmware = contract['firmware']
    for valve, pin in firmware['valves'].items():
        if net_by_pin_name.get(('U3', pin)) != f'/{valve}_CTRL':
            differences.append(f'summary: valve {valve} on {pin}, but {pin} goes to {net_by_pin_name.get(("U3", pin))}')
    for ain, signal in firmware['adc'].items():
        if net_by_pin_name.get(('U4', ain)) not in (f'/{signal}', f'/{signal}_ADC'):
            differences.append(f'summary: {ain} = {signal}, but {ain} goes to {net_by_pin_name.get(("U4", ain))}')
    return [Result('firmware.contract', 'XIAO and ADC pins = firmware contract', PASS if not differences else FAIL,
                   str(len(differences)), '0',
                   '; '.join(differences[:5]) + (' -> update the firmware and verification/data/firmware_contract.json'
                                                 if differences else ''))]


TESTS = [erc, drc, assembly, bom_matches_schematic, jlc_rotations, mounting_holes, antenna_keepout, current_capacity,
         firmware_contract, fabrication_up_to_date]


def tests(ctx):
    results = []
    for test in TESTS:
        try:
            results += test(ctx)
        except Exception as e:
            results.append(Result(test.__name__, test.__name__, ERROR, type(e).__name__, '',
                                  traceback.format_exc(limit=3).strip().splitlines()[-1]))
    return results


if __name__ == '__main__':
    from common import Context
    from run import print_results
    ctx = Context.create()
    try:
        print_results(tests(ctx))
    finally:
        ctx.close()
