from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pcbnew
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.path import Path
from matplotlib.transforms import IdentityTransform

LAYERS = ('F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu')
LAYER_ID = {'F.Cu': pcbnew.F_Cu, 'In1.Cu': pcbnew.In1_Cu, 'In2.Cu': pcbnew.In2_Cu, 'B.Cu': pcbnew.B_Cu}
ARC_TO_POLYGON_MAX_ERROR = pcbnew.FromMM(0.002)

mm = pcbnew.ToMM


@dataclass(frozen=True)
class Grid:
    x0: float
    y0: float
    h: float
    nx: int
    ny: int

    @classmethod
    def over_board(cls, board, h: float) -> 'Grid':
        x0, y0, x1, y1 = board_extent(board)
        return cls(x0, y0, h, int(np.ceil((x1 - x0) / h - 1e-9)), int(np.ceil((y1 - y0) / h - 1e-9)))

    def cell(self, x: float, y: float) -> tuple[int, int]:
        i = min(max(int((y - self.y0) // self.h), 0), self.ny - 1)
        j = min(max(int((x - self.x0) // self.h), 0), self.nx - 1)
        return i, j

    def disc(self, x: float, y: float, r: float) -> tuple[np.ndarray, np.ndarray]:
        i0, j0 = self.cell(x, y)
        k = int(np.ceil(r / self.h)) + 1
        ii, jj = np.mgrid[max(i0 - k, 0):min(i0 + k + 1, self.ny), max(j0 - k, 0):min(j0 + k + 1, self.nx)]
        xc = self.x0 + (jj + 0.5) * self.h
        yc = self.y0 + (ii + 0.5) * self.h
        inside = (xc - x) ** 2 + (yc - y) ** 2 <= r * r
        if not inside.any():
            return np.array([i0]), np.array([j0])
        return ii[inside], jj[inside]


def board_extent(board) -> tuple[float, float, float, float]:
    outline = pcbnew.SHAPE_POLY_SET()
    if not board.GetBoardPolygonOutlines(outline, False) or outline.OutlineCount() == 0:
        raise RuntimeError('could not get the board outline (Edge.Cuts)')
    xs, ys = [], []
    for k in range(outline.OutlineCount()):
        contour = outline.Outline(k)
        for n in range(contour.PointCount()):
            point = contour.CPoint(n)
            xs.append(point.x)
            ys.append(point.y)
    return mm(min(xs)), mm(min(ys)), mm(max(xs)), mm(max(ys))


def net_polygons(board, net: str, layer: str) -> pcbnew.SHAPE_POLY_SET:
    layer_id = LAYER_ID[layer]
    polygons = pcbnew.SHAPE_POLY_SET()
    for zone in board.Zones():
        if zone.GetIsRuleArea() or zone.GetNetname() != net or not zone.IsOnLayer(layer_id):
            continue
        polygons.Append(zone.GetFilledPolysList(layer_id))
    for track in board.GetTracks():
        if track.GetNetname() != net or not track.IsOnLayer(layer_id):
            continue
        if track.Type() == pcbnew.PCB_VIA_T and not track.FlashLayer(layer_id):
            continue
        track.TransformShapeToPolygon(polygons, layer_id, 0, ARC_TO_POLYGON_MAX_ERROR, pcbnew.ERROR_INSIDE)
    for pad in board.GetPads():
        if pad.GetNetname() != net or not pad.IsOnLayer(layer_id):
            continue
        if pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH and not pad.FlashLayer(layer_id):
            continue
        pad.TransformShapeToPolygon(polygons, layer_id, 0, ARC_TO_POLYGON_MAX_ERROR, pcbnew.ERROR_INSIDE)
    polygons.Simplify()
    return polygons


def pad_polygon(pad, layer: str) -> pcbnew.SHAPE_POLY_SET:
    polygons = pcbnew.SHAPE_POLY_SET()
    pad.TransformShapeToPolygon(polygons, LAYER_ID[layer], 0, ARC_TO_POLYGON_MAX_ERROR, pcbnew.ERROR_INSIDE)
    return polygons


def coverage(grid: Grid, polygons: pcbnew.SHAPE_POLY_SET) -> np.ndarray:
    if polygons.OutlineCount() == 0:
        return np.zeros((grid.ny, grid.nx), np.float32)
    fractured = pcbnew.SHAPE_POLY_SET(polygons)
    fractured.Fracture()
    vertices, codes = [], []
    for k in range(fractured.OutlineCount()):
        contour = fractured.Outline(k)
        n = contour.PointCount()
        if n < 3:
            continue
        points = np.empty((n + 1, 2))
        for m in range(n):
            point = contour.CPoint(m)
            points[m] = (point.x, point.y)
        points[n] = points[0]
        vertices.append(points)
        codes.append([Path.MOVETO] + [Path.LINETO] * (n - 1) + [Path.CLOSEPOLY])
    cells = np.concatenate(vertices) * 1e-6
    cells[:, 0] = (cells[:, 0] - grid.x0) / grid.h
    cells[:, 1] = grid.ny - (cells[:, 1] - grid.y0) / grid.h
    renderer = RendererAgg(grid.nx, grid.ny, 72)
    graphics_context = renderer.new_gc()
    graphics_context.set_antialiased(True)
    graphics_context.set_snap(False)
    graphics_context.set_linewidth(0.0)
    renderer.draw_path(graphics_context, Path(cells, np.concatenate(codes)), IdentityTransform(), (0, 0, 0, 1))
    return (np.asarray(renderer.buffer_rgba())[:, :, 3] / 255.0).astype(np.float32)


@dataclass
class Drill:
    name: str
    x: float
    y: float
    diameter: float
    solid: bool


def net_drills(board, net: str) -> list[Drill]:
    drills = []
    for track in board.GetTracks():
        if track.Type() == pcbnew.PCB_VIA_T and track.GetNetname() == net:
            position = track.GetPosition()
            drills.append(Drill(f'via({mm(position.x):.2f},{mm(position.y):.2f})', mm(position.x), mm(position.y),
                                mm(track.GetDrillValue()), False))
    for pad in board.GetPads():
        if pad.GetNetname() == net and pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH:
            position, drill = pad.GetPosition(), pad.GetDrillSize()
            drills.append(Drill(f'{pad.GetParentFootprint().GetReference()}.{pad.GetNumber()}', mm(position.x),
                                mm(position.y), mm(min(drill.x, drill.y)), True))
    return drills


def find_pad(board, ref: str, number: str):
    footprint = board.FindFootprintByReference(ref)
    if footprint is None:
        raise KeyError(f'footprint {ref} is not on the board')
    for pad in footprint.Pads():
        if pad.GetNumber() == str(number):
            return pad
    raise KeyError(f'pad {ref}.{number} does not exist')


def pad_layers(pad) -> list[str]:
    if pad.GetAttribute() == pcbnew.PAD_ATTRIB_PTH:
        return [layer for layer in LAYERS if pad.FlashLayer(LAYER_ID[layer])]
    return [layer for layer in LAYERS if pad.IsOnLayer(LAYER_ID[layer])]
