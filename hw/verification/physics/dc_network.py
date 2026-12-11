from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
import scipy.sparse.linalg as spl

try:
    from .copper import LAYERS, Grid, coverage, find_pad, net_drills, net_polygons, pad_layers, pad_polygon
except ImportError:
    from copper import LAYERS, Grid, coverage, find_pad, net_drills, net_polygons, pad_layers, pad_polygon


@dataclass(frozen=True)
class Stackup:
    thickness: dict = field(default_factory=lambda: {'F.Cu': 35e-6, 'In1.Cu': 17.5e-6, 'In2.Cu': 17.5e-6,
                                                     'B.Cu': 35e-6})
    dielectric: tuple = (0.2104e-3, 1.065e-3, 0.2104e-3)
    via_plating: float = 20e-6
    resistivity_20c: float = 1.724e-8
    temperature_coefficient: float = 0.00393
    temperature: float = 20.0

    @property
    def conductivity(self) -> float:
        return 1.0 / (self.resistivity_20c * (1 + self.temperature_coefficient * (self.temperature - 20.0)))

    def depth(self, layer: str) -> float:
        z, depths = 0.0, {}
        for k, name in enumerate(LAYERS):
            depths[name] = z + self.thickness[name] / 2
            z += self.thickness[name] + (self.dielectric[k] if k < len(self.dielectric) else 0.0)
        return depths[layer]


STACKUP = Stackup()


class NetBuildError(RuntimeError):
    pass


class DCNetwork:
    def __init__(self, board, net: str, h: float, terminals: dict[str, list[tuple[str, str]]],
                 stackup: Stackup = STACKUP):
        start = time.time()
        self.net, self.h, self.stackup = net, h, stackup
        self.grid = grid = Grid.over_board(board, h)
        layer_coverage = {layer: coverage(grid, net_polygons(board, net, layer)) for layer in LAYERS}
        self.layers = [layer for layer in LAYERS if layer_coverage[layer].any()]
        self.coverage = {layer: layer_coverage[layer] for layer in self.layers}

        ids, count = {}, 0
        for layer in self.layers:
            has_copper = layer_coverage[layer] > 0
            index = np.full(has_copper.shape, -1, np.int64)
            index[has_copper] = np.arange(count, count + int(has_copper.sum()))
            ids[layer], count = index, count + int(has_copper.sum())
        self._ids = ids

        merge_from, merge_to = [], []

        def merge(nodes):
            nodes = np.unique(nodes[nodes >= 0])
            if nodes.size > 1:
                merge_from.append(np.full(nodes.size - 1, nodes[0]))
                merge_to.append(nodes[1:])
            return nodes

        self.drills = net_drills(board, net)
        interlayer_links = []
        conductivity = stackup.conductivity
        for drill in self.drills:
            ii, jj = grid.disc(drill.x, drill.y, drill.diameter / 2)
            ii_ring, jj_ring = grid.disc(drill.x, drill.y, drill.diameter / 2 + h)
            per_layer = []
            for layer in self.layers:
                nodes = merge(ids[layer][ii, jj])
                if not nodes.size:
                    nodes = merge(ids[layer][ii_ring, jj_ring])
                if nodes.size:
                    per_layer.append((layer, nodes[0]))
            for (layer_a, node_a), (layer_b, node_b) in zip(per_layer, per_layer[1:]):
                dz = abs(stackup.depth(layer_b) - stackup.depth(layer_a))
                d = drill.diameter * 1e-3
                area = np.pi * d * d / 4 if drill.solid else np.pi * d * stackup.via_plating
                interlayer_links.append((node_a, node_b, conductivity * area / dz))

        self.terminals = {}
        for name, pads in terminals.items():
            all_nodes = []
            for ref, number in pads:
                pad = find_pad(board, ref, number)
                if pad.GetNetname() != net:
                    raise NetBuildError(f'{ref}.{number} is on net {pad.GetNetname()!r}, not {net!r}')
                for layer in pad_layers(pad):
                    if layer not in ids:
                        continue
                    mask = (coverage(grid, pad_polygon(pad, layer)) >= 0.5) & (ids[layer] >= 0)
                    if not mask.any():
                        position = pad.GetPosition()
                        i, j = grid.cell(position.x * 1e-6, position.y * 1e-6)
                        mask[i, j] = ids[layer][i, j] >= 0
                    all_nodes.append(ids[layer][mask])
            nodes = merge(np.concatenate(all_nodes) if all_nodes else np.array([], np.int64))
            if not nodes.size:
                raise NetBuildError(f'terminal {name} ({pads}) does not touch {net} copper on the grid')
            self.terminals[name] = nodes[0]

        if merge_from:
            a, b = np.concatenate(merge_from), np.concatenate(merge_to)
            merges = sp.coo_matrix((np.ones(a.size), (a, b)), shape=(count, count))
            _, label = csg.connected_components(merges, directed=False)
        else:
            label = np.arange(count)
        self._label = label
        self.cell_count = count
        self.terminals = {k: int(label[v]) for k, v in self.terminals.items()}

        rows, cols, values = [], [], []
        for layer in self.layers:
            index, fraction = ids[layer], layer_coverage[layer]
            sheet_conductance = conductivity * stackup.thickness[layer]
            for (di, dj) in ((0, 1), (1, 0)):
                p = index[:index.shape[0] - di, :index.shape[1] - dj]
                q = index[di:, dj:]
                fp = fraction[:fraction.shape[0] - di, :fraction.shape[1] - dj]
                fq = fraction[di:, dj:]
                both = (p >= 0) & (q >= 0)
                cp, cq = fp[both].astype(float), fq[both].astype(float)
                rows.append(label[p[both]])
                cols.append(label[q[both]])
                values.append(sheet_conductance * 2 * cp * cq / (cp + cq))
        for (node_a, node_b, conductance) in interlayer_links:
            rows.append(np.array([label[node_a]]))
            cols.append(np.array([label[node_b]]))
            values.append(np.array([conductance]))
        i, j, g = np.concatenate(rows), np.concatenate(cols), np.concatenate(values)
        distinct = i != j
        i, j, g = i[distinct], j[distinct], g[distinct]
        node_count = int(label.max()) + 1
        adjacency = sp.coo_matrix((g, (i, j)), shape=(node_count, node_count)).tocsr()
        adjacency = adjacency + adjacency.T
        self.G = (sp.diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency).tocsr()
        self.node_count = node_count
        self.link_count = len(interlayer_links)
        self.build_seconds = time.time() - start
        self._lu = None
        self._reference = None

    def solve(self, reference: str, sources: dict[str, dict[str, float]]) -> 'Solution':
        start = time.time()
        reference_node = self.terminals[reference]
        _, component = csg.connected_components(self.G, directed=False)
        connected = component == component[reference_node]
        isolated = sorted(t for t, n in self.terminals.items() if not connected[n])
        free = np.flatnonzero(connected & (np.arange(self.node_count) != reference_node))
        position = np.full(self.node_count, -1)
        position[free] = np.arange(free.size)
        if self._lu is None or self._reference != reference_node:
            reduced = self.G[free][:, free].tocsc()
            self._lu = spl.splu(reduced, permc_spec='COLAMD')
            self._reference = reference_node
        injections = np.zeros((free.size, len(sources)))
        for k, currents in enumerate(sources.values()):
            for terminal, current in currents.items():
                if position[self.terminals[terminal]] >= 0:
                    injections[position[self.terminals[terminal]], k] += current
        potentials = self._lu.solve(injections)
        V = np.full((self.node_count, len(sources)), np.nan)
        V[free] = potentials
        V[reference_node] = 0.0
        return Solution(self, list(sources), V, isolated, time.time() - start)

    def layer_map(self, V: np.ndarray, layer: str) -> np.ndarray:
        index = self._ids[layer]
        out = np.full(index.shape, np.nan)
        out[index >= 0] = V[self._label[index[index >= 0]]]
        return out


@dataclass
class Solution:
    network: DCNetwork
    sources: list
    V: np.ndarray
    isolated: list
    solve_seconds: float

    def potential(self, terminal: str, weights: dict[str, float] | None = None) -> float:
        w = np.array([1.0 if weights is None else weights.get(s, 0.0) for s in self.sources])
        return float(self.V[self.network.terminals[terminal]] @ w)

    def response(self, terminal: str) -> dict[str, float]:
        return dict(zip(self.sources, self.V[self.network.terminals[terminal]].tolist()))
