from __future__ import annotations

import math

import networkx as nx
import pcbnew

to_mm, from_mm = pcbnew.ToMM, pcbnew.FromMM
TEMPERATURE_RISE_C = 20.0
OUTER_COPPER_MM, INNER_COPPER_MM = 0.035, 0.0175
VIA_PLATING_MM = 0.018
MM2_TO_MIL2 = 1550.0031
UNLIMITED = 1e9


def ipc2221_current(area_mm2: float, outer_layer: bool = True) -> float:
    k = 0.048 if outer_layer else 0.024
    return k * TEMPERATURE_RISE_C ** 0.44 * (area_mm2 * MM2_TO_MIL2) ** 0.725


def track_capacity(width_mm: float, outer_layer: bool) -> float:
    return ipc2221_current(width_mm * (OUTER_COPPER_MM if outer_layer else INNER_COPPER_MM), outer_layer)


def via_capacity(drill_mm: float) -> float:
    return ipc2221_current(math.pi * drill_mm * VIA_PLATING_MM, True)


class CopperNet:
    def __init__(self, board, net: str):
        self.net = net
        self.layers = list(board.GetEnabledLayers().CuStack())
        self.outer_layers = {pcbnew.F_Cu, pcbnew.B_Cu}
        self.graph = nx.DiGraph()
        tracks = [t for t in board.GetTracks() if t.GetNetname() == net and t.GetClass() != 'PCB_VIA']
        vias = [v for v in board.GetTracks() if v.GetNetname() == net and v.GetClass() == 'PCB_VIA']
        pads = [(f.GetReference(), p) for f in board.GetFootprints() for p in f.Pads() if p.GetNetname() == net]
        zones = [z for z in board.Zones() if z.GetNetname() == net and not z.GetIsRuleArea() and not z.IsTeardropArea()]

        self.pad_nodes = {}
        for ref, pad in pads:
            pad_layers = [layer for layer in self.layers if pad.IsOnLayer(layer)]
            nodes = [('pad', ref, pad.GetNumber(), layer) for layer in pad_layers]
            self.pad_nodes.setdefault((ref, pad.GetNumber()), []).extend(nodes)
            for a, b in zip(nodes, nodes[1:]):
                self._add_edge(a, b, UNLIMITED)

        for index, via in enumerate(vias):
            via_layers = [layer for layer in self.layers if via.IsOnLayer(layer)]
            capacity = via_capacity(to_mm(via.GetDrillValue()))
            for a, b in zip(via_layers, via_layers[1:]):
                self._add_edge(('via', index, a), ('via', index, b), capacity)

        segments = []
        for track in tracks:
            start, end = track.GetStart(), track.GetEnd()
            segments.append((track.GetLayer(), to_mm(start.x), to_mm(start.y), to_mm(end.x), to_mm(end.y),
                             to_mm(track.GetWidth())))
        endpoints = [(layer, x, y, w) for (layer, ax, ay, bx, by, w) in segments for (x, y) in ((ax, ay), (bx, by))]
        self.points = {}
        for (layer, ax, ay, bx, by, width) in segments:
            dx, dy = bx - ax, by - ay
            length2 = dx * dx + dy * dy

            def projection(x, y):
                return 0.0 if length2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length2))

            split_positions = {0.0, 1.0}
            junctions = []
            for (other_layer, x, y, other_width) in endpoints:
                if other_layer == layer:
                    t = projection(x, y)
                    if math.hypot(x - (ax + t * dx), y - (ay + t * dy)) <= width / 2 + other_width / 2 + 1e-4:
                        junctions.append((t, self._point(layer, x, y, other_width)))
            for index, via in enumerate(vias):
                if via.IsOnLayer(layer):
                    vx, vy = to_mm(via.GetPosition().x), to_mm(via.GetPosition().y)
                    t = projection(vx, vy)
                    if math.hypot(vx - (ax + t * dx), vy - (ay + t * dy)) <= width / 2 + to_mm(via.GetWidth(layer)) / 2 - 1e-3:
                        junctions.append((t, ('via', index, layer)))
            for ref, pad in pads:
                if pad.IsOnLayer(layer):
                    px, py = to_mm(pad.GetPosition().x), to_mm(pad.GetPosition().y)
                    t = projection(px, py)
                    if pad.HitTest(pcbnew.VECTOR2I(from_mm(ax + t * dx), from_mm(ay + t * dy)), int(from_mm(width / 2))):
                        junctions.append((t, ('pad', ref, pad.GetNumber(), layer)))
            split_positions |= {round(t, 6) for t, _ in junctions}
            nodes = [self._point(layer, ax + t * dx, ay + t * dy, width) for t in sorted(split_positions)]
            for a, b in zip(nodes, nodes[1:]):
                if a != b:
                    self._add_edge(a, b, track_capacity(width, layer in self.outer_layers))
            for t, node in junctions:
                node_on_track = self._point(layer, ax + round(t, 6) * dx, ay + round(t, 6) * dy, width)
                if node != node_on_track:
                    self._add_edge(node, node_on_track, UNLIMITED)

        self.zone_nodes = {}
        filled = {}
        for index, zone in enumerate(zones):
            for layer in self.layers:
                if zone.IsOnLayer(layer) and zone.HasFilledPolysForLayer(layer):
                    filled[(index, layer)] = zone.GetFilledPolysList(layer)
                    self.zone_nodes.setdefault(layer, []).append(('zone', index, layer))
        for node, (layer, x, y, width) in list(self.points.items()):
            position = pcbnew.VECTOR2I(from_mm(x), from_mm(y))
            for (index, zone_layer), polygons in filled.items():
                if zone_layer == layer and polygons.Collide(position, int(from_mm(width / 2))):
                    self._add_edge(node, ('zone', index, layer), UNLIMITED)
        for (index, layer), polygons in filled.items():
            for ref, pad in pads:
                if pad.IsOnLayer(layer) and polygons.Collide(pad.GetPosition(), self._pad_radius(pad, layer)):
                    self._add_edge(('pad', ref, pad.GetNumber(), layer), ('zone', index, layer), UNLIMITED)
            for via_index, via in enumerate(vias):
                if via.IsOnLayer(layer) and polygons.Collide(via.GetPosition(), int(via.GetWidth(layer) / 2 + from_mm(0.05))):
                    self._add_edge(('via', via_index, layer), ('zone', index, layer), UNLIMITED)

    @staticmethod
    def _pad_radius(pad, layer):
        return int(max(pad.GetSize(layer).x, pad.GetSize(layer).y) / 2)

    def _point(self, layer, x, y, width):
        node = ('p', layer, round(x * 1000), round(y * 1000))
        if node not in self.points or self.points[node][3] < width:
            self.points[node] = (layer, x, y, width)
        return node

    def _add_edge(self, a, b, capacity):
        for u, v in ((a, b), (b, a)):
            if self.graph.has_edge(u, v):
                self.graph[u][v]['capacity'] = min(UNLIMITED, self.graph[u][v]['capacity'] + capacity)
            else:
                self.graph.add_edge(u, v, capacity=capacity)

    def nodes_of(self, terminal):
        if terminal == 'zone':
            return [n for nodes in self.zone_nodes.values() for n in nodes]
        _, ref, number = terminal
        nodes = self.pad_nodes.get((ref, str(number)))
        if not nodes:
            raise KeyError(f'{ref}.{number} is not on net {self.net}')
        return nodes

    def capacity(self, sources, sinks) -> float:
        graph = self.graph.copy()
        for terminal in sources:
            for node in self.nodes_of(terminal):
                graph.add_edge('SOURCE', node, capacity=UNLIMITED)
        for terminal in sinks:
            for node in self.nodes_of(terminal):
                graph.add_edge(node, 'SINK', capacity=UNLIMITED)
        if 'SOURCE' not in graph or 'SINK' not in graph:
            return 0.0
        return nx.maximum_flow_value(graph, 'SOURCE', 'SINK')
