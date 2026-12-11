import re, math
import pcbnew

mm = pcbnew.FromMM

def _tokens(d):
    for m in re.finditer(r'[MLHVCSQTAZmlhvcsqtaz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?', d):
        yield m.group(0)

def _arc(p0, rx, ry, phi, fa, fs, p1, nmin=8):
    x1, y1 = p0; x2, y2 = p1
    if rx == 0 or ry == 0 or (x1 == x2 and y1 == y2): return [p1]
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    xp, yp = c * dx + s * dy, -s * dx + c * dy
    lam = (xp * xp) / (rx * rx) + (yp * yp) / (ry * ry)
    if lam > 1: rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * yp * yp - ry * ry * xp * xp
    den = rx * rx * yp * yp + ry * ry * xp * xp
    k = math.sqrt(max(0.0, num / den)) * (-1 if fa == fs else 1)
    cxp, cyp = k * rx * yp / ry, -k * ry * xp / rx
    cx = c * cxp - s * cyp + (x1 + x2) / 2; cy = s * cxp + c * cyp + (y1 + y2) / 2
    def ang(u, v): return math.atan2(v, u)
    t1 = ang((xp - cxp) / rx, (yp - cyp) / ry)
    dt = ang((-xp - cxp) / rx, (-yp - cyp) / ry) - t1
    if fs and dt < 0: dt += 2 * math.pi
    if not fs and dt > 0: dt -= 2 * math.pi
    n = max(nmin, int(abs(dt) * max(rx, ry) / 0.02) + 1)
    n = min(n, 256)
    out = []
    for i in range(1, n + 1):
        t = t1 + dt * i / n
        out.append((cx + rx * c * math.cos(t) - ry * s * math.sin(t), cy + rx * s * math.cos(t) + ry * c * math.sin(t)))
    return out

def _cubic(p0, p1, p2, p3, n=16):
    return [((1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0],
             (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1])
            for t in (i / n for i in range(1, n + 1))]

def _quad(p0, p1, p2, n=12):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]) for t in (i / n for i in range(1, n + 1))]

def path_contours(d):
    toks = list(_tokens(d)); i = 0; cmd = None; cur = (0.0, 0.0); start = cur; contours = []; pts = []
    def num():
        nonlocal i; v = float(toks[i]); i += 1; return v
    while i < len(toks):
        if re.match(r'[A-Za-z]', toks[i]): cmd = toks[i]; i += 1
        if cmd == 'M':
            if len(pts) > 2: contours.append(pts)
            cur = (num(), num()); start = cur; pts = [cur]; cmd = 'L'
        elif cmd == 'L': cur = (num(), num()); pts.append(cur)
        elif cmd == 'H': cur = (num(), cur[1]); pts.append(cur)
        elif cmd == 'V': cur = (cur[0], num()); pts.append(cur)
        elif cmd == 'C':
            p1 = (num(), num()); p2 = (num(), num()); p3 = (num(), num()); pts += _cubic(cur, p1, p2, p3); cur = p3
        elif cmd == 'Q':
            p1 = (num(), num()); p2 = (num(), num()); pts += _quad(cur, p1, p2); cur = p2
        elif cmd == 'A':
            rx, ry, phi, fa, fs = num(), num(), num(), int(num()), int(num()); p = (num(), num())
            pts += _arc(cur, rx, ry, phi, fa, fs, p); cur = p
        elif cmd in 'Zz':
            if len(pts) > 2: contours.append(pts)
            pts = []; cur = start
        else:
            raise ValueError(f'unsupported SVG command: {cmd}')
    if len(pts) > 2: contours.append(pts)
    return contours

def _inside(pt, poly):
    x, y = pt; c = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1: c = not c
    return c

def _area(poly):
    return 0.5 * sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]))

def place(board, svg_path, layer, x_left, y_top, width_mm, mirror=False):
    x_left, y_top, width_mm = float(x_left), float(y_top), float(width_mm)
    s = open(svg_path, encoding='utf-8').read()
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', s).group(1).split()]
    k = width_mm / vb[2]
    contours = []
    for d in re.findall(r'<path[^>]*\sd="([^"]+)"', s):
        contours += path_contours(d)

    def tx(p):
        x = (p[0] - vb[0]) * k; y = (p[1] - vb[1]) * k
        if mirror: x = width_mm - x
        return (x_left + x, y_top + y)
    polys = [[tx(p) for p in c] for c in contours]

    depth = [sum(1 for j, q in enumerate(polys) if j != i and _inside(p[0], q)) for i, p in enumerate(polys)]
    outers = [i for i, dpt in enumerate(depth) if dpt % 2 == 0]
    holes = {i: [] for i in outers}
    for i, dpt in enumerate(depth):
        if dpt % 2 == 1:
            cont = [o for o in outers if _inside(polys[i][0], polys[o])]
            if cont: holes[min(cont, key=lambda o: abs(_area(polys[o])))].append(i)
    n = 0
    for o in outers:
        ps = pcbnew.SHAPE_POLY_SET(); ps.NewOutline()
        for x, y in polys[o]: ps.Append(mm(x), mm(y))
        for h in holes[o]:
            ps.NewHole()
            for x, y in polys[h]: ps.Append(mm(x), mm(y), 0, ps.HoleCount(0) - 1)
        try: ps.Fracture()
        except TypeError: ps.Fracture(pcbnew.SHAPE_POLY_SET.PM_FAST)
        sh = pcbnew.PCB_SHAPE(board); sh.SetShape(pcbnew.SHAPE_T_POLY); sh.SetPolyShape(ps)
        sh.SetFilled(True); sh.SetWidth(0); sh.SetLayer(layer); board.Add(sh); n += 1
    return n
