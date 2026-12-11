#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from common import ERROR, FAIL, PASS, WARN, Context, Result, parse_si

NGSPICE = 'ngspice'
LIBRARIES = ('models.lib', 'board.lib')
CIRCUITS = HERE / 'circuits'
CASE_TIMEOUT_S = 300
CHANNELS = (1, 2, 3, 4)

DESCRIPTION = 'aquanode SPICE regression tests (ngspice) with PASS/FAIL limits.'

EPILOG = '''\
Usage:
  python3 verification/sim/tests.py              all of them against the current repository (~30 s on 12 threads)
  python3 verification/sim/tests.py short esd    only some of them (keys: valve pwm short hot_plug reverse
                                                 startup vdet esd surge four)
  From the suite: from sim.tests import tests; tests(ctx) -> list[Result].
Exit code 1 on any FAIL or ERROR. Everything generated (params.inc, netlists, logs) goes to ctx.tmp,
never to the repository; on an ERROR the script keeps ctx.tmp and prints where it is.

Files:
  tests.py         cases, limits, model check, params.inc generation and parallel execution
  models.lib       device models fitted to the datasheets of the JLC parts (not vendor models)
  board.lib        board blocks (input, logic, 5V_ANA, valve channel, moisture input, valve, adapter);
                   the topology is copied by hand from the schematic, the values are {R16}, {C11}...
  circuits/*.cir   one template per test: @VAR@ is a case variable; the lines between @BEGIN_CHANNELS
                   and @END_CHANNELS are repeated for the 4 channels (@N@)

Where the values come from:
  - From the schematic (kicad-cli netlist): every R, C and L, one .param per part (.param R16=10000).
    A test whose parts are missing or unparsable ends in ERROR.
  - Fixed DC-bias loss of the ceramics (board.lib): C3 x0.6 at 12 V; C7 x0.85; C5+C6 x0.55 at 5 V;
    C8 x0.7; C50 x0.8; C52 x0.9 at 3.3 V. 100 nF parts unchanged. C4 and L1 do not appear because the
    AP63205 is behavioural.
  - Assumptions not in the schematic: ideal CV/CC 12 V adapter with 1000 uF and 2 m of cable
    (0.13 ohm, 2 uH); C1 ESR 0.1 ohm (0.05 ohm in the worst hot-plug case); 20-60 ohm and 10-200 mH
    valve (the real one is unknown); 2 x 0.5 mm2 hose (69 mohm/m, 0.65 uH/m, 70 pF/m); 100-150 mA XIAO
    that resets when its 3V3 falls below 2.7 V; 3.3 V GPIO with 30 ohm output; 5 mA moisture sensors;
    25 C ambient.

Models checked against the schematic: before simulating, every modelled part must still be the same
part (by LCSC code, or by value when it has no LCSC field). Otherwise every test using that model ends
in ERROR: an outdated model never passes. When a part changes, refit its model in models.lib (or its
block in board.lib) and update MODELS in tests.py; a topology change needs board.lib edited by hand.

Tests and limits (DS = datasheet absolute maximum or value, design = design rule, FW = firmware threshold;
reference = result against the 2026-11-24 schematic):
  sim.valve.vds_peak      valve 1 turn-off: 20 ohm/200 mH no hose, 20/10 mH and 60/10 mH with 30 m
                          VDS < 30 V (DS, no avalanche rating)                                     13.21 V
  sim.pwm.p_mosfet        hold PWM 20 kHz 40 %: mean Q10 power < 0.25 W (design 1)                  10.5 mW
  sim.pwm.p_diode         same: mean D10 power < 0.5 W (design 1)                                    105 mW
  sim.short.tj_typ        short at the terminal, 3 m and 10 m, 5 A adapter: Tj < 150 C (DS)            67 C
  sim.short.tj_maxvt      same with the max VGS(th) AO3400A: Tj < 150 C, else WARN (design 2)   163 C (WARN)
  sim.short.protection    XIAO reset or PTC trip within 2 s (design 3)                                1.31 s
  sim.hot_plug.i2t_f1     hot plug of the 5 A adapter: pulse I2t < 22 % of the F1 melting I2t
                          (Littelfuse rule for ~100 000 pulses)                                          4.6 %
  sim.hot_plug.v12_peak   +12V < 15 V, the SMBJ15A VRWM (DS)                                          12.62 V
  sim.reverse.v12_min     5 A adapter reversed (-12.6 V): +12V >= -0.3 V, AP63205 min VIN (DS)        -0.002 V
  sim.reverse.i_f1        same, settled: I(F1) < 1 mA (design: Q1 off)                                   9 uA
  sim.startup.gate        GPIO high impedance with 11 kohm (worst) and 45 kohm (ESP32-C6, D3) pull-up:
                          gate < 0.65 V, min VGS(th) of the AO3400A (DS)                               0.546 V
  sim.vdet.connected      valve connected, MOSFET off, +12V = 10.5 V: V_DET > 1.3 V (FW)                1.88 V
  sim.vdet.cut            cut wire, D?0 leakage 100 uA, wet terminal 100 kohm, +12V = 12.6 V:
                          V_DET < 0.7 V (FW)                                                              0.44 V
  sim.vdet.switched_on    MOSFET on with 0.6 A, hot corner: V_DET < 0.1 V (design)                       4.2 mV
  sim.esd.5v_ana          +-8 kV contact ESD on moisture input 1 pin 3: 5V_ANA < 5.5 V (DS AVDD)         5.04 V
  sim.surge.5v_ana        1 kV 1.2/50 us surge, 42 ohm: 5V_ANA < 5.5 V (DS)                              5.21 V
  sim.surge.i_adc         same: ADC pin current < 10 mA (DS)                                              5.0 mA
  sim.four.5v_ana         four valves together, 3 A adapter: 5V_ANA within 4.8-5.2 V (DS L78M05AB)      4.99 V
  sim.four.v12_min        same: +12V >= 10.2 V and the XIAO does not reset (design 4)                  11.67 V
  sim.four.v12_closing    closing all four: +12V < 13 V and VDS < 30 V (design 5)                      12.02 V
  Design notes:
  1. PWM: box at 70 C, design Tj <= ~100 C. Q10 0.25 W x 125 C/W = +31 C; D10 0.5 W x 55 C/W = +28 C.
  2. With a high-threshold AO3400A the discharge of C1 and the adapter capacitor saturates it for
     ~0.2 ms on a dead short at the terminal (163 C). Accepted on 2026-11-24 as low risk, hence WARN.
  3. The PTC trips within 0.5 s at 8 A; at the ~5 A of the adapter, scaling by I2t, ~1.3 s; 2 s
     leaves 50 % margin.
  4. 85 % of 12 V, the usual minimum pull-in voltage of a 12 V solenoid; the L78M05 also needs >= 7 V.
  5. Adapter + 1 V: the coil energy stays in D10-D40 and must not lift the rail. Far below 15 V.

Out of scope on purpose: only realistic cases with the supply policy (one 12 V adapter limited to
<= 5 A per board). Not tested: 24 V adapters, 24 V DC or AC on the inputs, 12 V on sensor pins, swapped
wires, large unlimited supplies or batteries. Reverse polarity is tested because the board protects
against it (Q1). Crosstalk between valve and sensor wires in one hose and the real hiccup behaviour
of a current-limited adapter are not simulated either.

Adding a test: a template in circuits/ that includes models.lib, params.inc and board.lib, uses {Rxx}
for schematic values and outputs its results with meas or let + print ("name = value" lines). Then a
function returning a Test (blocks used, rows produced, cases, evaluate), added to ALL_TESTS.
'''


@dataclass(frozen=True)
class Model:
    part: str
    refs: tuple[str, ...]
    lcsc: str
    value: str


MODELS = {
    'AO3400A': Model('AO3400A (Q10-Q40)', ('Q10', 'Q20', 'Q30', 'Q40'), 'C20917', 'AO3400A'),
    'AO4407A': Model('AO4407A (Q1)', ('Q1',), 'C16072', 'AO4407A'),
    'US1M': Model('US1M (D10-D40)', ('D10', 'D20', 'D30', 'D40'), 'C412437', 'US1M'),
    'SMBJ15A': Model('SMBJ15A (D2)', ('D2',), 'C19077569', 'SMBJ15A'),
    'BZT52C15': Model('BZT52C15 (D1)', ('D1',), 'C19077412', 'BZT52C15'),
    'SS14': Model('SS14 (D3)', ('D3',), 'C2480', 'SS14'),
    'L78M05': Model('L78M05 (U2)', ('U2',), 'C58069', 'L78M05ABDT-TR'),
    'AP63205': Model('AP63205 (U1)', ('U1',), 'C2071056', 'AP63205WU-7'),
    'SRV05-4': Model('SRV05-4 (U5)', ('U5',), 'C7420376', 'SRV05-4'),
    'TLA2528': Model('TLA2528 (U4, input ESD diodes)', ('U4',), 'C2866175', 'TLA2528IRTER'),
    'PTC': Model('PTC SMD1812B110TF/33 (F10-F40)', ('F10', 'F20', 'F30', 'F40'), 'C269134', '1.1A/33V'),
    'F1': Model('fuse 0466005 (F1)', ('F1',), 'C57525', '5A'),
    'LED_REVERSED': Model('red LED KT-0603R (D5)', ('D5',), 'C2286', 'RED'),
    'LED_CHANNEL': Model('red LED KT-0603R (D11-D41)', ('D11', 'D21', 'D31', 'D41'), 'C2286', 'RED'),
    'LED_GREEN': Model('green LED KT-0805G (D4)', ('D4',), 'C2297', 'GREEN'),
}

F1_MELTING_I2T = 2.5
Q_VDS_MAX = 30.0
Q_VGS_TH_MIN = 0.65
Q_TJ_MAX = 150.0
Q_RTHJA = 125.0
D_RTHJA = 55.0
TVS_VRWM = 15.0
ADC_AVDD_MAX = 5.5
ADC_PIN_CURRENT_MAX = 10e-3
U1_VIN_MIN = -0.3
V5ANA_MIN, V5ANA_MAX = 4.8, 5.2

BOX_AMBIENT_C = 70.0
PWM_MOSFET_POWER_MAX = 0.25
PWM_DIODE_POWER_MAX = 0.5
PROTECTION_TIME_MAX = 2.0
VDET_CONNECTED_MIN = 1.3
VDET_CUT_MAX = 0.7
VDET_SWITCHED_ON_MAX = 0.1
I2T_PULSE_FRACTION = 0.22
V12_MIN_FOUR_VALVES = 10.2
V12_CLOSING_MAX = 13.0


def channel_refs(n):
    return [f'R{n}0', f'R{n}1', f'R{n}2', f'R{n}3', f'R{n}4', f'C{n}0']


def moisture_refs(n):
    return [f'R{n}5', f'R{n}6', f'C{n}1']


BLOCKS = {
    'INPUT': (['F1', 'AO4407A', 'BZT52C15', 'SMBJ15A', 'LED_REVERSED', 'LED_GREEN'], ['R1', 'R5', 'C1', 'C2', 'C3', 'C7']),
    '5V_ANA': (['L78M05', 'SRV05-4'], ['C8', 'C9', 'C50', 'R4']),
    'LOGIC': (['AP63205', 'SS14', 'L78M05', 'SRV05-4'], ['C5', 'C6', 'C52', 'C8', 'C9', 'C50', 'R4']),
    'CHANNEL1': (['PTC', 'US1M', 'LED_CHANNEL', 'AO3400A'], channel_refs(1)),
    'CHANNELS': (['PTC', 'US1M', 'LED_CHANNEL', 'AO3400A'], sum((channel_refs(n) for n in CHANNELS), [])),
    'DIVIDERS': ([], sum(([f'R{n}3', f'R{n}4'] for n in CHANNELS), [])),
    'MOISTURE1': (['SRV05-4', 'TLA2528'], moisture_refs(1)),
}


@dataclass
class Case:
    name: str
    template: str
    variables: dict = field(default_factory=dict)
    weight: float = 1.0


@dataclass
class Test:
    key: str
    blocks: tuple[str, ...]
    rows: list[tuple[str, str, str]]
    cases: list[Case]
    evaluate: Callable[[dict], list[Result]]


class MissingMeasurement(Exception):
    pass


def expand_template(text: str, variables: dict) -> str:
    def repeat_per_channel(match):
        return ''.join(match.group(1).replace('@N@', str(n)) for n in CHANNELS)
    text = re.sub(r'^@BEGIN_CHANNELS\n(.*?)^@END_CHANNELS\n', repeat_per_channel, text, flags=re.S | re.M)
    for name, value in variables.items():
        text = text.replace(f'@{name}@', str(value))
    unresolved = sorted(set(re.findall(r'@[A-Z0-9_]+@', text)))
    if unresolved:
        raise ValueError(f'template variables without a value: {", ".join(unresolved)}')
    return text


def read_log(log: Path) -> dict:
    data, errors = {}, []
    lines = log.read_text(errors='replace').replace('\r', '\n').splitlines()
    for i, line in enumerate(lines):
        match = re.match(r'^\s*([a-z_][a-z0-9_]*)\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)', line)
        if match:
            data[match.group(1)] = float(match.group(2))
            continue
        match = re.search(r'\bmeas(?:ure)?\s+\w+\s+(\w+)\b.*failed', line, re.I)
        if match:
            data[match.group(1).lower()] = None
            continue
        if re.search(r'error|aborted|timestep too small|singular matrix', line, re.I) \
                and not re.search(r'measure|out of interval', line, re.I):
            following = lines[i + 1] if i + 1 < len(lines) else ''
            if not re.search(r'meas', following, re.I):
                preceding = lines[i - 1].strip() if i > 0 else ''
                errors.append(f'{preceding} -> {line.strip()}' if preceding else line.strip())
    data['__errors__'] = errors
    return data


def run_ngspice(circuit: Path) -> dict:
    log = circuit.with_suffix('.log')
    start = time.time()
    try:
        with open(log, 'w') as f:
            completed = subprocess.run([NGSPICE, '-b', circuit.name], cwd=circuit.parent, stdout=f,
                                       stderr=subprocess.STDOUT, timeout=CASE_TIMEOUT_S)
        data = read_log(log)
        if completed.returncode != 0:
            data['__errors__'].append(f'ngspice exited with code {completed.returncode}')
    except subprocess.TimeoutExpired:
        data = {'__errors__': [f'ngspice did not finish within {CASE_TIMEOUT_S} s']}
    except FileNotFoundError:
        data = {'__errors__': [f'{NGSPICE} not found']}
    data['__log__'] = str(log)
    data['__seconds__'] = time.time() - start
    return data


def measurement(data: dict, case: str, key: str, optional: bool = False):
    case_data = data[case]
    if case_data.get('__errors__'):
        raise MissingMeasurement(f'{case}: the simulation failed: {case_data["__errors__"][0]} '
                                 f'(log: {case_data["__log__"]})')
    value = case_data.get(key.lower())
    if value is None and not optional:
        raise MissingMeasurement(f'{case}: measurement {key} is missing (log: {case_data["__log__"]})')
    return value


def number(x: float, decimals: int = 2) -> str:
    return f'{x:.{decimals}f}'


def duration(t: float) -> str:
    return f'{number(t * 1e3, 1)} ms' if t < 1 else f'{number(t, 2)} s'


def outdated_models(components: dict) -> dict[str, str]:
    outdated = {}
    for key, model in MODELS.items():
        problems = []
        for ref in model.refs:
            component = components.get(ref)
            if component is None:
                problems.append(f'{ref} is no longer in the schematic')
                continue
            lcsc = (component.fields.get('LCSC') or '').strip()
            if lcsc and lcsc != model.lcsc:
                problems.append(f'{ref} is {lcsc} ("{component.value}") and the model is for {model.lcsc}')
            elif not lcsc and component.value.strip() != model.value:
                problems.append(f'{ref} is "{component.value}" without an LCSC code and the model is for '
                                f'{model.value} ({model.lcsc})')
        if problems:
            outdated[key] = '; '.join(problems)
    return outdated


def write_params(components: dict, destination: Path) -> dict[str, float]:
    def natural_order(ref):
        match = re.match(r'([A-Z]+)(\d+)', ref)
        return (match.group(1), int(match.group(2))) if match else (ref, 0)
    values, lines = {}, []
    for ref in sorted(components, key=natural_order):
        if not re.fullmatch(r'[RCL]\d+', ref):
            continue
        try:
            value = parse_si(components[ref].value)
        except ValueError:
            continue
        values[ref] = value
        lines.append(f'.param {ref}={value:.6g}')
    destination.write_text('\n'.join(lines) + '\n')
    return values


HOSE_30M = dict(RC=2.07, LC='20u', CC='2.1n')
NO_HOSE = dict(RC='1m', LC='1n', CC='1p')


def test_valve() -> Test:
    cases = [
        Case('turn_off_20R_200mH_0m', 'valve_turn_off.cir', dict(RV=20, LV='200m', METERS=0, **NO_HOSE), 2),
        Case('turn_off_20R_10mH_30m', 'valve_turn_off.cir', dict(RV=20, LV='10m', METERS=30, **HOSE_30M), 2),
        Case('turn_off_60R_10mH_30m', 'valve_turn_off.cir', dict(RV=60, LV='10m', METERS=30, **HOSE_30M), 2),
    ]
    row_id = 'sim.valve.vds_peak'
    name = 'Valve turn-off: VDS peak of Q10'
    limit = f'< {number(Q_VDS_MAX, 0)} V'

    def evaluate(d):
        rows = [(measurement(d, c.name, 'vds_pk'), measurement(d, c.name, 'ion'), c) for c in cases]
        worst = max(rows, key=lambda r: r[0])[0]
        detail = '; '.join(f'{c.variables["RV"]} ohm/{c.variables["LV"]}H, {c.variables["METERS"]} m: '
                           f'{number(v)} V ({number(i)} A)' for v, i, c in rows)
        return [Result(row_id, name, PASS if worst < Q_VDS_MAX else FAIL, f'{number(worst)} V', limit,
                       detail + ('' if worst < Q_VDS_MAX else '. Check D10 (US1M) and its connection between '
                                                              'V_POS and V_NEG.'))]
    return Test('valve', ('INPUT', 'LOGIC', 'CHANNEL1'), [(row_id, name, limit)], cases, evaluate)


def test_pwm() -> Test:
    base = dict(RV=20, LV='10m', FPWM='20k', DUTY=0.4, T0='0.2m', T1='3.2m', T2='5.2m')
    cases = [Case('pwm_20R_10mH_0m', 'valve_pwm.cir', dict(base, METERS=0, **NO_HOSE), 6),
             Case('pwm_20R_10mH_30m', 'valve_pwm.cir', dict(base, METERS=30, **HOSE_30M), 6)]
    mosfet_id, diode_id = 'sim.pwm.p_mosfet', 'sim.pwm.p_diode'
    mosfet_name = 'Hold PWM 20 kHz 40 %: mean power in Q10'
    diode_name = 'Hold PWM 20 kHz 40 %: mean power in D10'
    mosfet_limit, diode_limit = f'< {number(PWM_MOSFET_POWER_MAX)} W', f'< {number(PWM_DIODE_POWER_MAX, 1)} W'

    def evaluate(d):
        mosfet = {c.variables['METERS']: measurement(d, c.name, 'p_q') for c in cases}
        diode = {c.variables['METERS']: measurement(d, c.name, 'p_d') for c in cases}
        hold = {c.variables['METERS']: measurement(d, c.name, 'i_hold') for c in cases}
        worst_mosfet, worst_diode = max(mosfet.values()), max(diode.values())

        def per_hose(powers):
            return ', '.join(f'{m} m: {number(v * 1e3, 1)} mW (hold {number(hold[m] * 1e3, 0)} mA)'
                             for m, v in powers.items())
        tj_mosfet = BOX_AMBIENT_C + worst_mosfet * Q_RTHJA
        tj_diode = BOX_AMBIENT_C + worst_diode * D_RTHJA
        return [Result(mosfet_id, mosfet_name, PASS if worst_mosfet < PWM_MOSFET_POWER_MAX else FAIL,
                       f'{number(worst_mosfet * 1e3, 1)} mW', mosfet_limit,
                       f'20 ohm/10 mH valve; {per_hose(mosfet)}. Tj ~ {number(tj_mosfet, 0)} C with '
                       f'{number(BOX_AMBIENT_C, 0)} C in the box.'),
                Result(diode_id, diode_name, PASS if worst_diode < PWM_DIODE_POWER_MAX else FAIL,
                       f'{number(worst_diode * 1e3, 1)} mW', diode_limit,
                       f'{per_hose(diode)}. Tj ~ {number(tj_diode, 0)} C with {number(BOX_AMBIENT_C, 0)} C in the box.')]
    return Test('pwm', ('INPUT', 'LOGIC', 'CHANNEL1'),
                [(mosfet_id, mosfet_name, mosfet_limit), (diode_id, diode_name, diode_limit)], cases, evaluate)


def test_short() -> Test:
    corners = {'TYP': ('AO3400AT', 3.3), 'MAXVT': ('AO3400AT_MAXVT', 3.1)}
    stop = PROTECTION_TIME_MAX + 0.2
    cases = []
    for corner, (subcircuit, gate_voltage) in corners.items():
        for meters in (0, 3, 10):
            cases.append(Case(f'short_{corner}_{meters}m', 'valve_short.cir',
                              dict(QSUB=subcircuit, VG=gate_voltage, METERS=meters, RSH=f'{0.02 + 0.069 * meters:.4g}',
                                   LSH=f'{max(0.65e-6 * meters, 20e-9):.3g}', TSTOP=f'{stop:g}',
                                   TEND=f'{stop * 0.999:g}'), 40))
    typ_id, maxvt_id, protection_id = 'sim.short.tj_typ', 'sim.short.tj_maxvt', 'sim.short.protection'
    typ_name = 'Valve short (terminal, 3 m, 10 m), 5 A adapter: max Tj of Q10, typical MOSFET'
    maxvt_name = 'Valve short, 5 A adapter: max Tj of Q10 with maximum VGS(th) (1.45 V)'
    protection_name = 'Valve short: the protection acts (XIAO reset or PTC trip)'
    typ_limit = f'< {number(Q_TJ_MAX, 0)} C'
    maxvt_limit = f'< {number(Q_TJ_MAX, 0)} C (otherwise WARN)'
    protection_limit = f'<= {number(PROTECTION_TIME_MAX, 0)} s'
    location = {0: 'terminal', 3: '3 m', 10: '10 m'}

    def evaluate(d):
        junction, protection = {}, []
        for c in cases:
            corner, meters = c.name.split('_')[1], c.variables['METERS']
            tj = measurement(d, c.name, 'tj_max')
            above_start = measurement(d, c.name, 't_tj150', True)
            above_end = measurement(d, c.name, 't_tj150_end', True)
            extra = (f' ({number((above_end - above_start) * 1e3, 2)} ms > 150 C)'
                     if above_start is not None and above_end is not None else '')
            junction.setdefault(corner, []).append((tj, f'{location[meters]} {number(tj, 0)} C{extra}'))
            reset_time = measurement(d, c.name, 't_reset', True)
            trip_time = measurement(d, c.name, 't_ptc', True)
            events = [(reset_time - 0.01, 'XIAO reset')] if reset_time is not None else []
            events += [(trip_time - 0.01, 'PTC trip')] if trip_time is not None else []
            first = min(events) if events else None
            protection.append((first[0] if first else float('inf'), corner, location[meters],
                               first[1] if first else 'NONE', abs(measurement(d, c.name, 'i_end')),
                               measurement(d, c.name, 'v12_min')))
        results = []
        worst_typ = max(t for t, _ in junction['TYP'])
        results.append(Result(typ_id, typ_name, PASS if worst_typ < Q_TJ_MAX else FAIL, f'{number(worst_typ, 0)} C',
                              typ_limit, '; '.join(s for _, s in junction['TYP'])))
        worst_maxvt = max(t for t, _ in junction['MAXVT'])
        results.append(Result(maxvt_id, maxvt_name, PASS if worst_maxvt < Q_TJ_MAX else WARN,
                              f'{number(worst_maxvt, 0)} C', maxvt_limit,
                              '; '.join(s for _, s in junction['MAXVT']) + (
                                  '' if worst_maxvt < Q_TJ_MAX else
                                  '. Expected at the terminal: the capacitor discharge saturates a slow AO3400A '
                                  'for ~0.1 ms (accepted in the 2026-11-24 verification).')))
        slowest = max(protection, key=lambda p: p[0])
        detail = '; '.join(f'{corner} {where}: {what} at {duration(t) if t != float("inf") else "-"} '
                           f'(final I {number(i, 2)} A)' for t, corner, where, what, i, _ in protection)
        results.append(Result(protection_id, protection_name, PASS if slowest[0] <= PROTECTION_TIME_MAX else FAIL,
                              duration(slowest[0]) if slowest[0] != float('inf') else 'does not act',
                              protection_limit, detail))
        return results
    return Test('short', ('INPUT', 'LOGIC', 'CHANNEL1'),
                [(typ_id, typ_name, typ_limit), (maxvt_id, maxvt_name, maxvt_limit),
                 (protection_id, protection_name, protection_limit)], cases, evaluate)


def test_hot_plug() -> Test:
    cases = [Case('hot_plug_12V_esr100m', 'input_hot_plug.cir', dict(VADAPTER=12, ESR=0.1), 4),
             Case('hot_plug_12V6_esr50m', 'input_hot_plug.cir', dict(VADAPTER=12.6, ESR=0.05), 4)]
    i2t_id, peak_id = 'sim.hot_plug.i2t_f1', 'sim.hot_plug.v12_peak'
    i2t_name = 'Hot plug of the 5 A adapter: I2t of the F1 pulse versus its melting I2t'
    peak_name = 'Hot plug of the 5 A adapter: +12V peak (D2 must not conduct)'
    i2t_limit, peak_limit = f'< {number(I2T_PULSE_FRACTION * 100, 0)} %', f'< {number(TVS_VRWM, 0)} V'
    description = {'hot_plug_12V_esr100m': '12 V, C1 ESR 0.1 ohm',
                   'hot_plug_12V6_esr50m': '12.6 V (+5 %), ESR 0.05 ohm'}

    def evaluate(d):
        fraction = {c.name: measurement(d, c.name, 'i2t') / F1_MELTING_I2T for c in cases}
        peak = {c.name: measurement(d, c.name, 'v12_max') for c in cases}
        i2t_detail = '; '.join(f'{description[c]}: peak {number(measurement(d, c, "i_pk"), 0)} A, '
                               f'{number(measurement(d, c, "i2t"), 3)} A2s = {number(fraction[c] * 100, 1)} %'
                               for c in fraction)
        peak_detail = '; '.join(f'{description[c]}: {number(v, 2)} V, max I(D2) '
                                f'{number(measurement(d, c, "i_tvs_max") * 1e3, 1)} mA' for c, v in peak.items())
        worst_fraction, worst_peak = max(fraction.values()), max(peak.values())
        return [Result(i2t_id, i2t_name, PASS if worst_fraction < I2T_PULSE_FRACTION else FAIL,
                       f'{number(worst_fraction * 100, 1)} %', i2t_limit,
                       f'{i2t_detail}. F1 melting I2t = {number(F1_MELTING_I2T, 1)} A2s.'),
                Result(peak_id, peak_name, PASS if worst_peak < TVS_VRWM else FAIL, f'{number(worst_peak, 2)} V',
                       peak_limit, peak_detail)]
    return Test('hot_plug', ('INPUT', 'LOGIC', 'DIVIDERS'),
                [(i2t_id, i2t_name, i2t_limit), (peak_id, peak_name, peak_limit)], cases, evaluate)


def test_reverse() -> Test:
    cases = [Case('reverse_12V6', 'input_reverse_polarity.cir', dict(VADAPTER=12.6), 3)]
    voltage_id, current_id = 'sim.reverse.v12_min', 'sim.reverse.i_f1'
    voltage_name = 'Reverse polarity (5 A adapter at -12.6 V): minimum of +12V'
    current_name = 'Reverse polarity: settled current through F1'
    voltage_limit, current_limit = f'>= {number(U1_VIN_MIN, 1)} V', '< 1 mA'

    def evaluate(d):
        case = cases[0].name
        v = measurement(d, case, 'v12_min')
        i = measurement(d, case, 'i_f1_settled')
        peak = measurement(d, case, 'i_f1_pk')
        return [Result(voltage_id, voltage_name, PASS if v >= U1_VIN_MIN else FAIL, f'{number(v, 3)} V',
                       voltage_limit, f'VIN_RAW = {number(measurement(d, case, "vj1"), 2)} V; Q1 must stay off'),
                Result(current_id, current_name, PASS if i < 1e-3 else FAIL, f'{number(i * 1e6, 1)} uA',
                       current_limit, f'peak when plugging {number(peak * 1e3, 2)} mA')]
    return Test('reverse', ('INPUT', 'LOGIC', 'DIVIDERS'),
                [(voltage_id, voltage_name, voltage_limit), (current_id, current_name, current_limit)], cases, evaluate)


def test_startup() -> Test:
    pull_ups = {'11k': 'worst case, nRF52840', '45k': 'ESP32-C6, D3 = valve 1 during reset'}
    cases = [Case(f'startup_{r}', 'startup.cir', dict(RPU=r), 0.2) for r in pull_ups]
    row_id = 'sim.startup.gate'
    name = 'Startup with the XIAO internal pull-up (11 kohm and 45 kohm): gate of Q10-Q40'
    limit = f'< {number(Q_VGS_TH_MIN)} V'

    def evaluate(d):
        worst, parts = 0.0, []
        for c in cases:
            gates = [measurement(d, c.name, f'vg{n}') for n in CHANNELS]
            drains = [measurement(d, c.name, f'id{n}') for n in CHANNELS]
            worst = max(worst, *gates)
            parts.append(f'{c.variables["RPU"][:-1]} kohm ({pull_ups[c.variables["RPU"]]}): {number(max(gates), 3)} V, '
                         f'valve leakage with min VGS(th) at 85 C {number(max(drains) * 1e3, 3)} mA')
        return [Result(row_id, name, PASS if worst < Q_VGS_TH_MIN else FAIL, f'{number(worst, 3)} V', limit,
                       '; '.join(parts))]
    return Test('startup', ('CHANNELS',), [(row_id, name, limit)], cases, evaluate)


def test_vdet() -> Test:
    low_supply, high_supply = 10.5, 12.6
    cases = [Case('valve_detection', 'valve_detection.cir', dict(VLOW=low_supply, VHIGH=high_supply), 0.2)]
    connected_id, cut_id, on_id = 'sim.vdet.connected', 'sim.vdet.cut', 'sim.vdet.switched_on'
    connected_name = f'V_DET with the valve connected and the MOSFET off (+12V = {number(low_supply, 1)} V), 4 channels'
    cut_name = f'V_DET with a cut wire (D?0 leakage 100 uA, wet terminal 100 kohm, +12V = {number(high_supply, 1)} V)'
    on_name = 'V_DET with the MOSFET on (0.6 A, hot MOSFET, GPIO 3.1 V)'
    connected_limit = f'> {number(VDET_CONNECTED_MIN, 1)} V'
    cut_limit = f'< {number(VDET_CUT_MAX, 1)} V'
    on_limit = f'< {number(VDET_SWITCHED_ON_MAX, 1)} V'

    def evaluate(d):
        case = cases[0].name
        connected = [measurement(d, case, f'connected{n}') for n in CHANNELS]
        cut = [measurement(d, case, f'cut{n}') for n in CHANNELS]
        switched_on = [measurement(d, case, f'switched_on{n}') for n in CHANNELS]

        def listed(values, decimals):
            return ', '.join(number(x, decimals) for x in values)
        return [Result(connected_id, connected_name, PASS if min(connected) > VDET_CONNECTED_MIN else FAIL,
                       f'{number(min(connected), 2)} V', connected_limit, f'channels 1-4: {listed(connected, 2)} V'),
                Result(cut_id, cut_name, PASS if max(cut) < VDET_CUT_MAX else FAIL, f'{number(max(cut), 2)} V',
                       cut_limit, f'channels 1-4: {listed(cut, 3)} V'),
                Result(on_id, on_name, PASS if max(switched_on) < VDET_SWITCHED_ON_MAX else FAIL,
                       f'{number(max(switched_on) * 1e3, 1)} mV', on_limit,
                       f'channels 1-4: {listed([x * 1e3 for x in switched_on], 1)} mV')]
    return Test('vdet', ('CHANNELS',),
                [(connected_id, connected_name, connected_limit), (cut_id, cut_name, cut_limit),
                 (on_id, on_name, on_limit)], cases, evaluate)


def test_esd() -> Test:
    cases = [Case('esd_plus_8kV', 'moisture_esd.cir', dict(VESD=8000), 2),
             Case('esd_minus_8kV', 'moisture_esd.cir', dict(VESD=-8000), 2)]
    row_id = 'sim.esd.5v_ana'
    name = '+-8 kV contact ESD on pin 3 of moisture input 1: 5V_ANA peak'
    limit = f'< {number(ADC_AVDD_MAX, 1)} V'

    def evaluate(d):
        peaks, parts = [], []
        for c in cases:
            positive = c.variables['VESD'] > 0
            peak = measurement(d, c.name, 'v5a_max')
            adc_voltage = measurement(d, c.name, 'vadc_max' if positive else 'vadc_min')
            adc_current = measurement(d, c.name, 'iadc_max' if positive else 'iadc_min')
            peaks.append(peak)
            parts.append(f'{"+" if positive else "-"}8 kV: 5V_ANA {number(peak, 3)} V (before '
                         f'{number(measurement(d, c.name, "v5a_initial"), 3)} V), ADC pin {number(adc_voltage, 2)} V '
                         f'and I {number(adc_current * 1e3, 1)} mA for < 1 us')
        worst = max(peaks)
        return [Result(row_id, name, PASS if worst < ADC_AVDD_MAX else FAIL, f'{number(worst, 3)} V', limit,
                       '; '.join(parts))]
    return Test('esd', ('5V_ANA', 'MOISTURE1'), [(row_id, name, limit)], cases, evaluate)


def test_surge() -> Test:
    cases = [Case('surge_1kV', 'moisture_surge.cir', dict(VSURGE=1000), 2)]
    rail_id, current_id = 'sim.surge.5v_ana', 'sim.surge.i_adc'
    rail_name = '1 kV 1.2/50 us surge (42 ohm, 30 m cable) on pin 3 of moisture input 1: 5V_ANA peak'
    current_name = '1 kV surge on pin 3 of moisture input 1: maximum current into the ADC pin'
    rail_limit, current_limit = f'< {number(ADC_AVDD_MAX, 1)} V', f'< {number(ADC_PIN_CURRENT_MAX * 1e3, 0)} mA'

    def evaluate(d):
        case = cases[0].name
        rail, current = measurement(d, case, 'v5a_max'), measurement(d, case, 'iadc_max')
        return [Result(rail_id, rail_name, PASS if rail < ADC_AVDD_MAX else FAIL, f'{number(rail, 2)} V', rail_limit,
                       f'ADC pin {number(measurement(d, case, "vadc_max"), 2)} V'),
                Result(current_id, current_name, PASS if current < ADC_PIN_CURRENT_MAX else FAIL,
                       f'{number(current * 1e3, 1)} mA', current_limit, '')]
    return Test('surge', ('5V_ANA', 'MOISTURE1'),
                [(rail_id, rail_name, rail_limit), (current_id, current_name, current_limit)], cases, evaluate)


def test_four_valves() -> Test:
    cases = [Case('four_valves_3A', 'four_valves.cir', dict(ILIM=3), 6)]
    rail_id, minimum_id, closing_id = 'sim.four.5v_ana', 'sim.four.v12_min', 'sim.four.v12_closing'
    rail_name = 'Four valves at once with a 3 A adapter: 5V_ANA within the L78M05 band'
    minimum_name = 'Four valves at once with a 3 A adapter: minimum of +12V'
    closing_name = 'Four valves at once: +12V peak when closing all four'
    rail_limit = f'{number(V5ANA_MIN, 1)}-{number(V5ANA_MAX, 1)} V'
    minimum_limit, closing_limit = f'>= {number(V12_MIN_FOUR_VALVES, 1)} V', f'< {number(V12_CLOSING_MAX, 0)} V'

    def evaluate(d):
        case = cases[0].name
        rail_min, rail_max = measurement(d, case, 'v5ana_min'), measurement(d, case, 'v5ana_max')
        v12_min, v12_on = measurement(d, case, 'v12_min'), measurement(d, case, 'v12_on')
        v12_closing = measurement(d, case, 'v12_max_off')
        vds = [measurement(d, case, f'vds_pk{n}') for n in CHANNELS]
        valve_current = [measurement(d, case, f'i_valve{n}') for n in CHANNELS]
        xiao_alive = measurement(d, case, 'alive_min') > 0.5
        rail_ok = V5ANA_MIN <= rail_min and rail_max <= V5ANA_MAX
        return [Result(rail_id, rail_name, PASS if rail_ok else FAIL, f'{number(rail_min, 2)}-{number(rail_max, 2)} V',
                       rail_limit, 'the L78M05 needs +12V >= 7 V'),
                Result(minimum_id, minimum_name, PASS if v12_min >= V12_MIN_FOUR_VALVES and xiao_alive else FAIL,
                       f'{number(v12_min, 2)} V', minimum_limit,
                       f'with all 4 open {number(v12_on, 2)} V, adapter {number(measurement(d, case, "i_supply_on"), 2)} A, '
                       f'{number(min(valve_current), 2)} A per valve; XIAO '
                       + ('does not reset' if xiao_alive else 'RESETS')),
                Result(closing_id, closing_name, PASS if v12_closing < V12_CLOSING_MAX and max(vds) < Q_VDS_MAX else FAIL,
                       f'{number(v12_closing, 2)} V', closing_limit,
                       f'max VDS of Q10-Q40 when closing: {number(max(vds), 2)} V (< 30 V)')]
    return Test('four', ('INPUT', 'LOGIC', 'CHANNELS'),
                [(rail_id, rail_name, rail_limit), (minimum_id, minimum_name, minimum_limit),
                 (closing_id, closing_name, closing_limit)], cases, evaluate)


ALL_TESTS = (test_valve, test_pwm, test_short, test_hot_plug, test_reverse, test_startup, test_vdet, test_esd,
             test_surge, test_four_valves)


def error_rows(test: Test, detail: str) -> list[Result]:
    return [Result(row[0], row[1], ERROR, '', row[2], detail) for row in test.rows]


def tests(ctx: Context, only=None) -> list[Result]:
    selected = [build() for build in ALL_TESTS]
    if only:
        selected = [t for t in selected if t.key in set(only)]
    try:
        components = ctx.components
    except Exception as e:
        return [r for t in selected for r in error_rows(t, f'could not read the schematic: {e}')]

    Path(ctx.tmp).mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix='sim_', dir=ctx.tmp))
    for library in LIBRARIES:
        shutil.copy(HERE / library, workdir / library)
    values = write_params(components, workdir / 'params.inc')
    outdated = outdated_models(components)
    if shutil.which(NGSPICE) is None:
        return [r for t in selected for r in error_rows(t, f'{NGSPICE} is not on the PATH')]

    runnable, results = [], {}
    for test in selected:
        problems = []
        for block in test.blocks:
            models, refs = BLOCKS[block]
            for key in dict.fromkeys(models):
                if key in outdated:
                    problems.append(f'the model of {MODELS[key].part} does not match the schematic part: {outdated[key]}')
            missing = [r for r in refs if r not in values]
            if missing:
                problems.append(f'missing in the schematic (or unparsable value): {", ".join(missing)}')
        problems = list(dict.fromkeys(problems))
        if problems:
            results[test.key] = error_rows(test, ' | '.join(problems))
        else:
            runnable.append(test)

    cases = []
    for test in runnable:
        for case in test.cases:
            text = expand_template((CIRCUITS / case.template).read_text(), dict(case.variables, CASE=case.name))
            circuit = workdir / f'{case.name}.cir'
            circuit.write_text(text)
            cases.append((case, circuit))
    cases.sort(key=lambda item: -item[0].weight)
    with ThreadPoolExecutor(max_workers=max(1, min(len(cases), os.cpu_count() or 4))) as executor:
        data = dict(zip((c.name for c, _ in cases), executor.map(run_ngspice, (circuit for _, circuit in cases))))

    for test in runnable:
        try:
            results[test.key] = test.evaluate(data)
        except MissingMeasurement as e:
            results[test.key] = error_rows(test, str(e))
    return [r for t in selected for r in results[t.key]]


def print_table(results: list[Result]):
    if not results:
        print('no test selected')
        return
    id_width = max(len(r.id) for r in results)
    value_width = max(len(r.value) for r in results)
    limit_width = max(len(r.limit) for r in results)
    print(f'{"status":6}  {"id":{id_width}}  {"value":>{value_width}}  {"limit":{limit_width}}  test')
    for r in results:
        print(f'{r.status:6}  {r.id:{id_width}}  {r.value:>{value_width}}  {r.limit:{limit_width}}  {r.name}')
        if r.detail:
            print(f'{"":8}{"":{id_width}}  -> {r.detail}')
    counts = {s: sum(r.status == s for r in results) for s in (PASS, WARN, FAIL, ERROR)}
    print('\n' + ', '.join(f'{n} {s}' for s, n in counts.items()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=DESCRIPTION, epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('only', nargs='*', help='test keys to run (default: all)')
    only = parser.parse_args().only
    start = time.time()
    ctx = Context.create()
    results = tests(ctx, only=only or None)
    print_table(results)
    print(f'total time: {time.time() - start:.0f} s')
    if any(r.status == ERROR for r in results):
        print(f'netlists and logs in {ctx.tmp}')
    else:
        ctx.close()
    sys.exit(1 if any(r.status in (FAIL, ERROR) for r in results) else 0)
