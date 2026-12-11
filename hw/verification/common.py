from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

HW_ROOT = Path(__file__).resolve().parent.parent
PROJECT = 'aquanode'
PROJECT_FILES = [f'{PROJECT}.kicad_pcb', f'{PROJECT}.kicad_pro', f'{PROJECT}.kicad_dru', f'{PROJECT}.kicad_sch',
                 f'{PROJECT}.kicad_sym', 'fp-lib-table', 'sym-lib-table']

PASS, FAIL, WARN, ERROR = 'PASS', 'FAIL', 'WARN', 'ERROR'


@dataclass
class Result:
    id: str
    name: str
    status: str
    value: str = ''
    limit: str = ''
    detail: str = ''


@dataclass
class Component:
    ref: str
    value: str
    footprint: str
    fields: dict = field(default_factory=dict)
    pins: dict = field(default_factory=dict)
    pin_functions: dict = field(default_factory=dict)


SI_PREFIX = {'p': 1e-12, 'n': 1e-9, 'u': 1e-6, 'm': 1e-3, '': 1, 'R': 1, 'k': 1e3, 'K': 1e3, 'M': 1e6, 'G': 1e9}


def parse_si(text: str) -> float:
    cleaned = text.strip().replace(',', '.').replace('µ', 'u').replace('Ω', '')
    match = re.match(r'^(\d+(?:\.\d+)?)\s*([pnumkKMGR]?)(\d*)', cleaned)
    if not match:
        raise ValueError(f'cannot parse component value {text!r}')
    number, prefix, decimals_after_prefix = match.groups()
    if decimals_after_prefix:
        number = f'{number}.{decimals_after_prefix}'
    return float(number) * SI_PREFIX[prefix]


ENGLISH_ENVIRONMENT = {**os.environ, 'LANG': 'C.UTF-8', 'LC_ALL': 'C.UTF-8'}


def kicad_cli(*args, cwd=None, accepted_exit_codes=(0, 5)):
    completed = subprocess.run(['kicad-cli', *map(str, args)], capture_output=True, text=True, cwd=cwd,
                               env=ENGLISH_ENVIRONMENT)
    if completed.returncode not in accepted_exit_codes:
        raise RuntimeError(f'kicad-cli {" ".join(map(str, args))} -> {completed.returncode}\n'
                           f'{completed.stdout}\n{completed.stderr}')
    return completed


class Context:
    def __init__(self, root: Path = HW_ROOT, tmp: Path | None = None):
        self.root = Path(root)
        self._owns_tmp = tmp is None
        self.tmp = Path(tmp or tempfile.mkdtemp(prefix='aquanode_verification_'))

    @classmethod
    def create(cls, root: Path = HW_ROOT):
        return cls(root)

    def close(self):
        if self._owns_tmp:
            shutil.rmtree(self.tmp, ignore_errors=True)

    @cached_property
    def project_copy(self) -> Path:
        copy = self.tmp / 'project'
        copy.mkdir(parents=True, exist_ok=True)
        for name in PROJECT_FILES:
            shutil.copy(self.root / name, copy)
        shutil.copytree(self.root / f'{PROJECT}.pretty', copy / f'{PROJECT}.pretty', dirs_exist_ok=True)
        return copy

    @property
    def schematic(self) -> Path:
        return self.project_copy / f'{PROJECT}.kicad_sch'

    @cached_property
    def drc(self) -> dict:
        report = self.tmp / 'drc.json'
        kicad_cli('pcb', 'drc', '--refill-zones', '--save-board', '--schematic-parity', '--severity-all',
                  '--format', 'json', '-o', report, self.project_copy / f'{PROJECT}.kicad_pcb')
        return json.loads(report.read_text())

    @property
    def filled_pcb(self) -> Path:
        _ = self.drc
        return self.project_copy / f'{PROJECT}.kicad_pcb'

    @cached_property
    def board(self):
        import pcbnew
        return pcbnew.LoadBoard(str(self.filled_pcb))

    @cached_property
    def components(self) -> dict[str, Component]:
        netlist = self.tmp / 'netlist.xml'
        kicad_cli('sch', 'export', 'netlist', '--format', 'kicadxml', '-o', netlist, self.schematic)
        root = ET.parse(netlist).getroot()
        components = {}
        for comp in root.iter('comp'):
            fields = {f.get('name'): (f.text or '') for f in comp.iter('field')}
            components[comp.get('ref')] = Component(comp.get('ref'), comp.findtext('value') or '',
                                                    comp.findtext('footprint') or '', fields)
        for net in root.iter('net'):
            for node in net.iter('node'):
                if node.get('ref') in components:
                    components[node.get('ref')].pins[node.get('pin')] = net.get('name')
                    components[node.get('ref')].pin_functions[node.get('pin')] = node.get('pinfunction') or ''
        return components

    def value_of(self, ref: str) -> float:
        return parse_si(self.components[ref].value)
