import argparse
import collections
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import pcbnew

VERSION = 'v0.1'
PROJECT = 'aquanode'
HERE = os.path.dirname(os.path.abspath(__file__))
ROTATION_TABLE = os.path.join(HERE, 'jlc_rotations.json')
XIAO_SOCKET = dict(lcsc='C22438157', comment='Female header 1x7 2.54mm 8.5mm', footprint='HDR-TH_7P-P2.54-V-F',
                   host='U3')
GERBER_LAYERS = 'F.Cu,In1.Cu,In2.Cu,B.Cu,F.Paste,B.Paste,F.Silkscreen,B.Silkscreen,F.Mask,B.Mask,Edge.Cuts'
DRC_REPORTED_VIOLATIONS = 5
to_mm = pcbnew.ToMM

DESCRIPTION = 'Generate the JLCPCB fabrication files for aquanode.'

EPILOG = '''\
Run from hw/ with the system Python (it provides pcbnew):
  python3 tools/fab_jlc.py [output_dir]          default output: fabrication/

It works on a temporary copy of the project: refills the zones and runs DRC with schematic
parity there, and stops if anything is wrong. The real project is not touched, except for
the schematic PDF (aquanode-schematic.pdf), which is regenerated.

Outputs:
  aquanode_v0.1_gerbers_JLC.zip            Gerbers (4 layers) and drills (PTH and NPTH apart). Upload as is.
  BOM_JLC.csv + CPL_JLC.csv                full assembly: SMD, THT (terminals, C1) and the two XIAO
                                           sockets (XS1/XS2)
  BOM_JLC_SMD_only.csv + CPL_JLC_SMD_only.csv
                                           SMD only: terminals, C1 and sockets soldered by hand

JLC corrections (table in tools/jlc_rotations.json, checked on 2026-11-24 against the
EasyEDA footprints):
  - rotation: JLC = KiCad - alpha, per LCSC code;
  - center: THT parts (terminals, C1) have their origin on pin 1, so the center of the pads
    is used; parts with "center": "fab" (U2, TO-252) use the center of the F.Fab body;
  - XIAO sockets have no symbol: they are added as XS1/XS2 at the center of each pad column
    of U3, rotation 90, not checked against the JLC footprint.
Always review the JLC placement preview before paying, especially XS1/XS2.

Order: 4-layer PCB, 1.6 mm, 60 x 58 mm. U4 (TLA2528, C2866175) had only 55 units in stock
at JLC on 2026-11-24: pre-order it if needed. XIAO sockets: C22438157 (1x7, 2.54 mm, 8.5 mm,
gold contacts), 2 per board.

Supply: a 12 V adapter limited to 5 A at most, for one board or for several chained through
J10. With a large unlimited supply or a battery, a short in a valve hose burns its MOSFET:
F1 does not protect it.

The verification suite imports bom_cpl_rows, write_bom and write_cpl to check that
fabrication/ is up to date.
'''


def jlc_rotation_table():
    with open(ROTATION_TABLE, encoding='utf-8') as f:
        return json.load(f)['parts']


def run_tool(*command):
    completed = subprocess.run(command, capture_output=True, text=True,
                               env={**os.environ, 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8'})
    if completed.returncode not in (0, DRC_REPORTED_VIOLATIONS):
        sys.exit(f'failed: {" ".join(command)}\n{completed.stdout}\n{completed.stderr}')
    return completed


def natural_key(ref):
    match = re.match(r'([A-Za-z]+)(\d+)', ref)
    return (match.group(1), int(match.group(2))) if match else (ref, 0)


def fab_body_center(footprint, ref):
    points = []
    for item in footprint.GraphicalItems():
        if item.GetLayer() == pcbnew.F_Fab and isinstance(item, pcbnew.PCB_SHAPE):
            if item.GetShape() == pcbnew.SHAPE_T_POLY:
                polygon = item.GetPolyShape()
                points += [(to_mm(polygon.CVertex(i).x), to_mm(polygon.CVertex(i).y))
                           for i in range(polygon.TotalVertices())]
            else:
                points += [(to_mm(item.GetStart().x), to_mm(item.GetStart().y)),
                           (to_mm(item.GetEnd().x), to_mm(item.GetEnd().y))]
    assert points, ref
    return ((min(p[0] for p in points) + max(p[0] for p in points)) / 2,
            (min(p[1] for p in points) + max(p[1] for p in points)) / 2)


def bom_cpl_rows(pcb_path):
    table = jlc_rotation_table()
    board = pcbnew.LoadBoard(str(pcb_path))
    rows = []
    for footprint in board.GetFootprints():
        attributes = footprint.GetAttributes()
        if attributes & (pcbnew.FP_EXCLUDE_FROM_BOM | pcbnew.FP_EXCLUDE_FROM_POS_FILES) or footprint.IsDNP():
            continue
        lcsc = footprint.GetFieldText('LCSC') if footprint.HasField('LCSC') else ''
        if not lcsc:
            continue
        ref, rotation = footprint.GetReference(), footprint.GetOrientationDegrees() % 360
        x, y = to_mm(footprint.GetPosition().x), to_mm(footprint.GetPosition().y)
        through_hole = bool(attributes & pcbnew.FP_THROUGH_HOLE)
        correction = table.get(lcsc)
        if through_hole:
            xs = [to_mm(p.GetPosition().x) for p in footprint.Pads()]
            ys = [to_mm(p.GetPosition().y) for p in footprint.Pads()]
            x, y = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        elif correction and correction.get('center') == 'fab':
            x, y = fab_body_center(footprint, ref)
        rotation = (rotation - (correction['alpha'] if correction else 0)) % 360
        rows.append(dict(ref=ref, value=footprint.GetValue(), fp=footprint.GetFPIDAsString().split(':')[-1],
                         lcsc=lcsc, x=x, y=-y, rot=rotation,
                         side='Top' if footprint.GetLayer() == pcbnew.F_Cu else 'Bottom', tht=through_hole,
                         missing_rotation=correction is None))
    host = board.FindFootprintByReference(XIAO_SOCKET['host'])
    pad_columns = collections.defaultdict(list)
    for pad in host.Pads():
        pad_columns[round(to_mm(pad.GetPosition().x), 1)].append(to_mm(pad.GetPosition().y))
    for index, column_x in enumerate(sorted(pad_columns), 1):
        ys = pad_columns[column_x]
        assert len(ys) == 7, (column_x, ys)
        rows.append(dict(ref=f'XS{index}', value=XIAO_SOCKET['comment'], fp=XIAO_SOCKET['footprint'],
                         lcsc=XIAO_SOCKET['lcsc'], x=column_x, y=-(min(ys) + max(ys)) / 2, rot=90.0, side='Top',
                         tht=True, missing_rotation=XIAO_SOCKET['lcsc'] not in table))
    rows.sort(key=lambda r: natural_key(r['ref']))
    return rows


def write_bom(rows, filename, selected=lambda r: True):
    groups = collections.OrderedDict()
    for row in rows:
        if selected(row):
            groups.setdefault((row['fp'], row['lcsc']), []).append(row)
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(['Comment', 'Designator', 'Footprint', 'LCSC', 'Quantity'])
        for (footprint, lcsc), group in groups.items():
            writer.writerow([group[0]['value'], ','.join(r['ref'] for r in group), footprint, lcsc, len(group)])
    return len(groups)


def write_cpl(rows, filename, selected=lambda r: True):
    count = 0
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(['Designator', 'Mid X', 'Mid Y', 'Layer', 'Rotation'])
        for row in rows:
            if selected(row):
                writer.writerow([row['ref'], f"{row['x']:.4f}", f"{row['y']:.4f}", row['side'], f"{row['rot']:.1f}"])
                count += 1
    return count


def smd_only(row):
    return not row['tht']


CSV_OUTPUTS = {
    'BOM_JLC.csv': (write_bom, lambda r: True),
    'CPL_JLC.csv': (write_cpl, lambda r: True),
    'BOM_JLC_SMD_only.csv': (write_bom, smd_only),
    'CPL_JLC_SMD_only.csv': (write_cpl, smd_only),
}


def copy_project(root, destination):
    for name in (f'{PROJECT}.kicad_pcb', f'{PROJECT}.kicad_pro', f'{PROJECT}.kicad_dru', f'{PROJECT}.kicad_sch',
                 f'{PROJECT}.kicad_sym', 'fp-lib-table', 'sym-lib-table'):
        shutil.copy(os.path.join(root, name), destination)
    shutil.copytree(os.path.join(root, f'{PROJECT}.pretty'), os.path.join(destination, f'{PROJECT}.pretty'))


def main():
    parser = argparse.ArgumentParser(description=DESCRIPTION, epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output_dir', nargs='?')
    arguments = parser.parse_args()
    root = os.path.dirname(HERE)
    output = os.path.abspath(arguments.output_dir) if arguments.output_dir else os.path.join(root, 'fabrication')
    os.makedirs(output, exist_ok=True)
    work = tempfile.mkdtemp(prefix='aquanode_fab_')
    copy_project(root, work)
    pcb = os.path.join(work, f'{PROJECT}.kicad_pcb')

    drc_report = os.path.join(work, 'drc.json')
    run_tool('kicad-cli', 'pcb', 'drc', '--refill-zones', '--save-board', '--schematic-parity', '--severity-all',
             '--format', 'json', '-o', drc_report, pcb)
    with open(drc_report) as f:
        drc = json.load(f)
    errors = [v for v in drc['violations'] if v['severity'] == 'error']
    warnings = collections.Counter(v['type'] for v in drc['violations'] if v['severity'] != 'error')
    print(f'DRC: {len(errors)} errors, {len(drc["unconnected_items"])} unconnected, '
          f'{len(drc["schematic_parity"])} parity issues; warnings {dict(warnings)}')
    if errors or drc['unconnected_items'] or drc['schematic_parity']:
        sys.exit('DRC has errors: nothing generated. Details in ' + drc_report)

    gerber_dir = os.path.join(work, 'gerber')
    os.makedirs(gerber_dir)
    run_tool('kicad-cli', 'pcb', 'export', 'gerbers', '--layers', GERBER_LAYERS, '-o', gerber_dir + '/', pcb)
    run_tool('kicad-cli', 'pcb', 'export', 'drill', '--format', 'excellon', '--excellon-units', 'mm',
             '--excellon-separate-th', '--generate-map', '--map-format', 'gerberx2', '-o', gerber_dir + '/', pcb)
    zip_path = os.path.join(output, f'{PROJECT}_{VERSION}_gerbers_JLC.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(os.listdir(gerber_dir)):
            archive.write(os.path.join(gerber_dir, name), name)
    print(f'Gerbers: {zip_path} ({len(os.listdir(gerber_dir))} files)')

    rows = bom_cpl_rows(pcb)
    unchecked = sorted({r['lcsc'] for r in rows if r['missing_rotation']})
    if unchecked:
        print(f'WARNING: parts without a checked rotation in {ROTATION_TABLE}: {unchecked}. '
              'Review their JLC placement preview.')
    for name, (writer, selected) in CSV_OUTPUTS.items():
        count = writer(rows, os.path.join(output, name), selected)
        print(f'{name}: {count} {"lines" if name.startswith("BOM") else "parts"}')

    run_tool('kicad-cli', 'sch', 'export', 'pdf', '-o', os.path.join(root, f'{PROJECT}-schematic.pdf'),
             os.path.join(root, f'{PROJECT}.kicad_sch'))
    print('Schematic PDF regenerated')
    shutil.rmtree(work)


if __name__ == '__main__':
    main()
