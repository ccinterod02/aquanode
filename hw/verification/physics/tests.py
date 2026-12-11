from __future__ import annotations

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

VERIFICATION_DIR = str(Path(__file__).resolve().parent.parent)
if VERIFICATION_DIR not in sys.path:
    sys.path.append(VERIFICATION_DIR)

from common import ERROR, FAIL, PASS, WARN, Context, Result

try:
    from .dc_network import STACKUP, DCNetwork
except ImportError:
    from dc_network import STACKUP, DCNetwork

GRID_STEP_MM = 0.1

CHANNELS = (1, 2, 3, 4)
VALVE_CURRENT_A = 1.1
BUCK_OUTPUT_A = 0.5
BUCK_INPUT_A = 0.25
SENSOR_CURRENT_A = 0.010
R4_CURRENT_A = 5.0 / 390
ADC_SUPPLY_A = 0.001
LDO_QUIESCENT_A = 0.005
LDO_INPUT_A = 4 * SENSOR_CURRENT_A + R4_CURRENT_A + ADC_SUPPLY_A + LDO_QUIESCENT_A
ADAPTER_LIMIT_A = 5.0

LIMIT_12V = 0.045
LIMIT_GND = 0.045
ADC_LSB = 5.0 / 4096
LIMIT_ADC = 0.005
LIMIT_ADC_WARN = 0.010

DESCRIPTION = 'DC voltage drop in the aquanode copper: +12V (In2 + F.Cu) and GND (F.Cu + In1 + B.Cu).'

EPILOG = '''\
Usage:
  python3 verification/physics/tests.py            these tests only, with a table (~20 s)
  python3 verification/physics/tests.py --keep     also keep the potential maps in the temporary dir
  python3 verification/run.py physics              inside the suite

Tests:
  physics.12v.F10..F40   drop on +12V from the Q1 source (pins 1-3) to the +12V pad of each PTC     <= 45 mV
  physics.12v.U1, U2     same to the buck input (U1.VIN) and the LDO input (U2.1)                     <= 45 mV
  physics.gnd.Q10..Q40   drop on GND from the source of each AO3400A to J1.2                         <= 45 mV
  physics.gnd.adc_valves largest GND difference between the ADC (U4.17 exposed pad and U4.9) and the
                         ground of the dividers and sensor inputs, any combination of valves          <= 5 mV
  physics.gnd.adc_total  same adding the XIAO return and the current of boards chained on J10
                         (<= 5 mV PASS, <= 10 mV WARN, more FAIL)
  Ground points of the ADC test, per channel: R?4.2 and C?0.2 (valve detection divider),
  R?5.2 and C?1.2 (sensor input), pin 2 of J3/J5/J7/J9 (sensor ground at its terminal).
  A terminal with no copper path to the reference FAILs with "no connection"; anything that
  prevents the calculation (a part that no longer exists, a pin on another net) is ERROR.
  Track and via current capacity (heating) is not measured here: see current.* in fast.py.

Method:
  1. The board copy with zones filled by kicad-cli. For each net and layer, zone fills (teardrops
     included), tracks, and vias and pads with copper on that layer are merged into one polygon.
     pcbnew BOX2I objects are not combined: merging boxes of temporary objects corrupted the heap.
  2. Square cells of h = 0.1 mm over the board outline; each cell stores the copper fraction of its
     area (exact-area rasterizer of Agg, matplotlib), within 0.05 % of the polygon area.
  3. Resistive network. Inside a layer, 4-neighbour cells are joined with g = sigma*t*hm(c1, c2), hm
     being the harmonic mean of the copper fractions, so a grid-aligned track keeps sigma*t*w/L.
     Vias: 20 um copper barrel between consecutive layers, g = sigma*pi*d*t_plating/dz. Through-hole
     pads (terminals, C1, XIAO socket): solid rod of the drill diameter, g = sigma*pi*d^2/4/dz.
     Cells inside a drill are merged into one node per layer, so current enters the plane along the
     barrel perimeter and no spurious point-source spreading resistance appears.
  4. Terminals: every pad where current enters, leaves or is measured is one equipotential node; the
     three source pins of Q1 are one terminal. Pads come from the schematic by net or by pin function
     (S of the MOSFETs, IN of the AP63205), never by fixed number.
  5. Reference 0 V: Q1 source for +12V, J1.2 for GND. The matrix is factored once (SuperLU, COLAMD
     ordering: MMD was 20x slower) and solved with one column per current source.
  6. Scenarios by superposition (the problem is linear, the vertices of the case space suffice):
     +12V every load on or off (64 cases, worst is all on); GND every valve on or off, XIAO at 0 or
     0.5 A, J10 at 0 A or whatever the 5 A adapter leaves free (64 cases); adc_valves only valves.
  7. Maps: drop_12v.png and drop_gnd.png in ctx.tmp/physics/ (all-on case).
  Resolution: at 0.1 mm +12V has ~280 000 nodes and GND ~700 000; drops come out 2-3 % above the
  converged value (conservative). Do not go above h = 0.15 mm: copper of the same net closer than
  2h (the 0.3 mm thermal relief gap) can be bridged by half-covered cells.

Assumptions:
  Stackup JLC04161H-7628 (prepreg 0.2104 mm, core 1.065 mm, prepreg 0.2104 mm), only affects barrel
  length. Copper F.Cu/B.Cu 35 um, In1/In2 17.5 um, via plating 20 um (IPC class 2), resistivity
  1.724e-8 ohm*m at 20 C (+0.393 %/C). Worst-case currents with a 12 V adapter limited to 5 A for
  this board and those chained on J10: 1.1 A per valve (PTC Ihold), buck input 0.25 A (0.5 A at 5 V,
  85 %), buck GND: 0.5 A enter through U3.13 and U1.4 takes Iout - Iin, LDO input 0.059 A (4 sensors
  x 10 mA, R4 12.8 mA, U4 1 mA, 5 mA quiescent), 4.71 A total through Q1 and J1.
  Not modelled: copper heating, internal and solder contact resistance, AC effects; series tracks
  outside these nets (VIN_RAW, VIN_F, V?_POS, V?_NEG) count in the limit budget instead.

Limits:
  +12V and GND, 45 mV each: 12 V valves need 85-90 % of nominal to open under pressure; with the
  adapter at -5 % the margin to the valve is 0.6-1.2 V and F1, Q1, the PTC and the AO3400A already
  take 0.25-0.45 V. All board copper in a valve loop gets 1 % of 12 V (120 mV); series tracks take
  ~23 mV (computed by hand on 2026-11-23), the remaining ~97 mV is split between +12V and GND and
  rounded down to 45 mV.
  ADC, 5 mV with a warning up to 10 mV, set by what the measurement needs, not by 1 LSB: capacitive
  moisture sensors give ~1.2-2.8 V with errors of tens of mV, and valve detection is a threshold with
  ~0.5 V of margin. 5 mV is 0.3 % of the sensor range (~4 LSB). A 1 LSB limit made a warning that
  always fired, which teaches people to ignore warnings (changed 2026-11-24).
  Reference results (2026-11-24): +12V to F10..F40 5.78/6.43/6.07/6.33 mV, U1/U2 1.15/4.24 mV;
  GND Q10..Q40 2.52/2.64/2.19/2.53 mV; ADC valves only 1.08 mV, total 1.49 mV.
  Everything scales with resistivity: copper at 60 C gives +16 %. For the thermal worst case change
  Stackup(temperature=...) in dc_network.py.
'''


def millivolts(v: float) -> str:
    return f'{v * 1e3:.2f} mV'


def pads_on_net(ctx, ref: str, net: str) -> list[tuple[str, str]]:
    component = ctx.components.get(ref)
    if component is None:
        raise KeyError(f'{ref} is not in the schematic')
    pins = sorted((p for p, n in component.pins.items() if n == net), key=lambda p: (len(p), p))
    if not pins:
        raise KeyError(f'{ref} has no pin on {net}')
    return [(ref, p) for p in pins]


def pads_with_function(ctx, ref: str, function: str, net: str) -> list[tuple[str, str]]:
    component = ctx.components.get(ref)
    if component is None:
        raise KeyError(f'{ref} is not in the schematic')
    pins = sorted((p for p, f in component.pin_functions.items() if f.rsplit('_', 1)[0] == function),
                  key=lambda p: (len(p), p))
    if not pins:
        raise KeyError(f'{ref} has no pin with function {function}')
    wrong = [p for p in pins if component.pins.get(p) != net]
    if wrong:
        raise KeyError(f'{ref}: pins {function} {wrong} are not on {net}')
    return [(ref, p) for p in pins]


def worst_case(solution, terminal: str, scenarios: list[dict], sign: float = 1.0):
    response = np.array([solution.response(terminal)[s] for s in solution.sources])
    weights = np.array([[scenario.get(s, 0.0) for s in solution.sources] for scenario in scenarios])
    values = sign * (weights @ response)
    k = int(np.argmax(values))
    return float(values[k]), scenarios[k]


def describe(scenario: dict) -> str:
    valves = [str(k) for k in CHANNELS if scenario.get(f'V{k}')]
    parts = [f'valves {"+".join(valves)}' if valves else 'no valves']
    if scenario.get('XIAO'):
        parts.append(f'XIAO {BUCK_OUTPUT_A:g} A')
    if scenario.get('CHAIN'):
        parts.append(f'J10 chain {scenario["CHAIN"]:.2f} A')
    return ', '.join(parts)


def save_potential_map(network: DCNetwork, V: np.ndarray, title: str, destination: Path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    grid = network.grid
    layers = [layer for layer in network.layers if network.coverage[layer].mean() > 0.05]
    figure = Figure(figsize=(5.2 * len(layers), 5))
    FigureCanvasAgg(figure)
    maps = [network.layer_map(V, layer) * 1e3 for layer in layers]
    low = min(np.nanmin(m) for m in maps)
    high = max(np.nanmax(m) for m in maps)
    for k, (layer, layer_map) in enumerate(zip(layers, maps)):
        axes = figure.add_subplot(1, len(layers), k + 1)
        image = axes.imshow(layer_map, extent=(grid.x0, grid.x0 + grid.nx * grid.h, grid.y0 + grid.ny * grid.h, grid.y0),
                            vmin=low, vmax=high, cmap='viridis')
        axes.set_title(layer)
        figure.colorbar(image, ax=axes, shrink=0.8, label='mV')
    figure.suptitle(title)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=70)


def map_note(network, V, title, destination):
    try:
        save_potential_map(network, V, title, destination)
        return f' Map: {destination} (deleted at the end unless tests.py --keep).'
    except Exception as e:
        return f' (no map: {e})'


def tests_12v(ctx) -> list[Result]:
    loads = {f'F{k}0': f'valve {k} PTC' for k in CHANNELS}
    loads.update({'U1': 'buck input', 'U2': 'LDO input'})
    terminals = {'Q1': pads_with_function(ctx, 'Q1', 'S', '+12V')}
    for ref in loads:
        terminals[ref] = pads_on_net(ctx, ref, '+12V')
    terminals['U1'] = pads_with_function(ctx, 'U1', 'IN', '+12V')

    network = DCNetwork(ctx.board, '+12V', GRID_STEP_MM, terminals)
    sources = {f'V{k}': {f'F{k}0': -VALVE_CURRENT_A} for k in CHANNELS}
    sources['BUCK'] = {'U1': -BUCK_INPUT_A}
    sources['LDO'] = {'U2': -LDO_INPUT_A}
    solution = network.solve('Q1', sources)
    scenarios = [dict(zip(sources, w)) for w in itertools.product((0, 1), repeat=len(sources))]
    total = 4 * VALVE_CURRENT_A + BUCK_INPUT_A + LDO_INPUT_A
    note = map_note(network, -solution.V @ np.ones(len(sources)), f'+12V drop from Q1 with {total:.2f} A',
                    ctx.tmp / 'physics' / 'drop_12v.png')

    results = []
    for ref, description in loads.items():
        name = f'+12V drop from the Q1 source to {ref} ({description})'
        if ref in solution.isolated:
            results.append(Result(f'physics.12v.{ref}', name, FAIL, 'no connection', f'<= {millivolts(LIMIT_12V)}',
                                  f'{ref} has no +12V copper path to Q1: check the In2 plane and its vias.'))
            continue
        value, _ = worst_case(solution, ref, scenarios, sign=-1.0)
        ok = value <= LIMIT_12V
        detail = f'Worst case: every load at once ({total:.2f} A through Q1).'
        if not results:
            detail += f' Grid {GRID_STEP_MM} mm, {network.node_count} nodes.' + note
        if not ok:
            detail = ('Too much drop: look for necks or cuts in In2 between Q1 and the load, and add vias in '
                      'parallel next to Q1 and next to the load. ' + detail)
        results.append(Result(f'physics.12v.{ref}', name, PASS if ok else FAIL, millivolts(value),
                              f'<= {millivolts(LIMIT_12V)}', detail))
    return results


def gnd_scenarios(with_logic: bool) -> list[dict]:
    scenarios = []
    for valves in itertools.product((0, 1), repeat=len(CHANNELS)):
        base = {f'V{k}': on for k, on in zip(CHANNELS, valves)}
        if not with_logic:
            scenarios.append(base)
            continue
        for xiao in (0, 1):
            own_current = sum(valves) * VALVE_CURRENT_A + xiao * BUCK_INPUT_A + LDO_INPUT_A
            spare = max(0.0, ADAPTER_LIMIT_A - own_current)
            for chain in (0.0, spare):
                scenarios.append({**base, 'XIAO': xiao, 'LDO': 1, 'CHAIN': chain})
    return scenarios


def tests_gnd(ctx) -> list[Result]:
    terminals = {ref: pads_on_net(ctx, ref, 'GND') for ref in ('J1', 'J10', 'U3', 'U1', 'U2', 'R4')}
    for k in CHANNELS:
        terminals[f'Q{k}0'] = pads_with_function(ctx, f'Q{k}0', 'S', 'GND')
    adc_grounds = [f'U4.{p}' for _, p in pads_on_net(ctx, 'U4', 'GND')]
    for terminal in adc_grounds:
        terminals[terminal] = [('U4', terminal.split('.')[1])]
    sensor_terminals = sorted((r for r, c in ctx.components.items()
                               if r.startswith('J') and '5V_ANA' in c.pins.values() and 'GND' in c.pins.values()),
                              key=lambda r: int(r[1:]))
    measurement_points = [f'{p}{k}{s}' for k in CHANNELS for p, s in (('R', 4), ('C', 0), ('R', 5), ('C', 1))]
    measurement_points += sensor_terminals
    for ref in measurement_points:
        terminals[ref] = pads_on_net(ctx, ref, 'GND')

    network = DCNetwork(ctx.board, 'GND', GRID_STEP_MM, terminals)
    sources = {f'V{k}': {f'Q{k}0': VALVE_CURRENT_A} for k in CHANNELS}
    sources['XIAO'] = {'U3': BUCK_OUTPUT_A, 'U1': -(BUCK_OUTPUT_A - BUCK_INPUT_A)}
    sources['LDO'] = {'U2': LDO_QUIESCENT_A, 'R4': R4_CURRENT_A, adc_grounds[-1]: ADC_SUPPLY_A,
                      **{j: SENSOR_CURRENT_A for j in sensor_terminals}}
    sources['CHAIN'] = {'J10': 1.0}
    solution = network.solve('J1', sources)
    all_scenarios = gnd_scenarios(with_logic=True)
    valve_scenarios = gnd_scenarios(with_logic=False)

    everything_on = {f'V{k}': 1 for k in CHANNELS}
    everything_on.update(XIAO=1, LDO=1,
                         CHAIN=max(0.0, ADAPTER_LIMIT_A - 4 * VALVE_CURRENT_A - BUCK_INPUT_A - LDO_INPUT_A))
    weights = np.array([everything_on.get(s, 0.0) for s in solution.sources])
    note = map_note(network, solution.V @ weights, f'GND potential relative to J1.2 ({describe(everything_on)})',
                    ctx.tmp / 'physics' / 'drop_gnd.png')

    results = []
    for k in CHANNELS:
        ref = f'Q{k}0'
        name = f'GND drop from the source of {ref} (valve {k}) to J1.2'
        if ref in solution.isolated:
            results.append(Result(f'physics.gnd.{ref}', name, FAIL, 'no connection', f'<= {millivolts(LIMIT_GND)}',
                                  f'{ref}.S has no GND copper path to J1.2.'))
            continue
        value, scenario = worst_case(solution, ref, all_scenarios)
        ok = value <= LIMIT_GND
        detail = f'Worst case: {describe(scenario)}.'
        if not results:
            detail += f' Grid {GRID_STEP_MM} mm, {network.node_count} nodes.' + note
        if not ok:
            detail = ('Too much drop: check the source vias to In1/B.Cu and the necks of the return towards J1. '
                      + detail)
        results.append(Result(f'physics.gnd.{ref}', name, PASS if ok else FAIL, millivolts(value),
                              f'<= {millivolts(LIMIT_GND)}', detail))

    isolated = [t for t in measurement_points + adc_grounds if t in solution.isolated]
    for key, scenarios, which in (('adc_valves', valve_scenarios, 'with the valve currents'),
                                  ('adc_total', all_scenarios, 'with valves, logic and J10 chain (<= 5 A through J1)')):
        name = f'GND difference between the ADC (U4) and dividers/sensor inputs, {which}'
        limit = f'<= {millivolts(LIMIT_ADC)} (0.3 % of the sensor range)'
        if isolated:
            results.append(Result(f'physics.gnd.{key}', name, FAIL, 'no connection', limit,
                                  f'No GND path to J1.2: {", ".join(isolated)}.'))
            continue
        response = {t: np.array([solution.response(t)[s] for s in solution.sources])
                    for t in measurement_points + adc_grounds}
        weights = np.array([[scenario.get(s, 0.0) for s in solution.sources] for scenario in scenarios])
        worst = (-1.0, None, None, None)
        worst_per_point = {}
        for point in measurement_points:
            for adc_ground in adc_grounds:
                difference = np.abs(weights @ (response[point] - response[adc_ground]))
                k = int(np.argmax(difference))
                worst_per_point[point] = max(worst_per_point.get(point, 0.0), float(difference[k]))
                if difference[k] > worst[0]:
                    worst = (float(difference[k]), point, adc_ground, scenarios[k])
        value, point, adc_ground, scenario = worst
        status = PASS if value <= LIMIT_ADC else WARN if value <= LIMIT_ADC_WARN else FAIL
        top = ', '.join(f'{q} {worst_per_point[q] * 1e3:.2f}'
                        for q in sorted(worst_per_point, key=worst_per_point.get, reverse=True)[:4])
        delta = response[point] - response[adc_ground]
        sign = np.sign(sum(scenario.get(s, 0.0) * delta[i] for i, s in enumerate(solution.sources))) or 1.0
        contributions = {}
        for i, source in enumerate(solution.sources):
            group = 'valves' if source.startswith('V') else {'XIAO': 'XIAO', 'LDO': 'LDO and sensors',
                                                             'CHAIN': 'chain'}[source]
            contributions[group] = contributions.get(group, 0.0) + sign * scenario.get(source, 0.0) * delta[i]
        split = ', '.join(f'{g} {x * 1e3:+.2f}' for g, x in contributions.items() if abs(x) >= 5e-6)
        detail = (f'{value / ADC_LSB:.2f} LSB. Worst: GND of {point} versus {adc_ground} ({describe(scenario)}); '
                  f'contributions (mV): {split}. The four worst points (mV): {top}.')
        if status != PASS:
            detail = (f'Above {millivolts(LIMIT_ADC)}; FAIL from {millivolts(LIMIT_ADC_WARN)}. The error disappears '
                      'when measuring with the valves off and no radio transmitting. Otherwise: join the U4 ground '
                      'and the divider ground at an In1 point the valve return does not cross. ' + detail)
        results.append(Result(f'physics.gnd.{key}', name, status, millivolts(value), limit, detail))
    return results


def tests(ctx) -> list[Result]:
    results = []
    for group, function in (('physics.12v', tests_12v), ('physics.gnd', tests_gnd)):
        try:
            results += function(ctx)
        except Exception as e:
            results.append(Result(f'{group}.error', f'DC drop on {group.split(".")[1].upper()}', ERROR, '', '',
                                  f'{type(e).__name__}: {e}'))
    return results


def table(results: list[Result]) -> str:
    rows = [('STATUS', 'ID', 'VALUE', 'LIMIT', 'TEST')] + [(r.status, r.id, r.value, r.limit, r.name) for r in results]
    widths = [max(len(row[k]) for row in rows) for k in range(4)]
    lines = ['  '.join(row[k].ljust(widths[k]) for k in range(4)) + '  ' + row[4] for row in rows]
    lines.insert(1, '-' * len(lines[0]))
    details = [f'  {r.id}: {r.detail}' for r in results if r.detail]
    return '\n'.join(lines + ['', 'Details:'] + details)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=DESCRIPTION, epilog=EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--keep', action='store_true', help='keep the temporary directory with the maps')
    keep = parser.parse_args().keep
    start = time.time()
    ctx = Context.create()
    results = []
    try:
        results = tests(ctx)
        print(table(results))
        print(f'\nAssumptions: copper {STACKUP.thickness["F.Cu"] * 1e6:.0f} um outer / '
              f'{STACKUP.thickness["In1.Cu"] * 1e6:.1f} um inner at {STACKUP.temperature:g} C; grid {GRID_STEP_MM} mm.')
        print(f'Time: {time.time() - start:.1f} s (includes the zone-filling DRC of the copy).')
    finally:
        if keep:
            print(f'Generated files in {ctx.tmp}')
        else:
            ctx.close()
    sys.exit(1 if any(r.status in (FAIL, ERROR) for r in results) else 0)
