"""FlightGear EF Typhoon (GPLv2, Maverick Alex and others) -> GeoFS glTF. This script is also GPLv2."""
import json, struct, io, os, copy, shutil, zipfile, math, collections, numpy as np, xml.etree.ElementTree as ET
from PIL import Image, ImageDraw, ImageFilter
SRC = '/home/claude/fg/eurofighter/'
OUT = '/mnt/user-data/outputs/fg/'
os.makedirs(OUT, exist_ok=True)

def read_ac(path):
    L = iter(open(path, errors='ignore').read().split('\n'))
    mats, objs = [], []
    def obj(parent, R, t, groups):
        o = {'name': '', 'P': None, 'faces': []}
        kind = parent
        for line in L:
            w = line.split()
            if not w: continue
            k = w[0]
            if k == 'name': o['name'] = line.split('"')[1]
            elif k == 'loc': t = t + R @ np.array(w[1:4], float)
            elif k == 'rot': R = R @ np.array(w[1:10], float).reshape(3, 3).T
            elif k == 'data': next(L)
            elif k == 'numvert':
                o['P'] = np.array([next(L).split()[:3] for _ in range(int(w[1]))], float) @ R.T + t
            elif k == 'SURF':
                kindf = int(w[1], 16) & 15
                m = int(next(L).split()[1]); n = int(next(L).split()[1])
                ids = [int(next(L).split()[0]) for _ in range(n)]
                if kindf == 0:
                    o['faces'] += [(ids[0], ids[i], ids[i + 1], m) for i in range(1, n - 1)]
            elif k == 'kids':
                if o['faces']:
                    o['groups'] = groups; objs.append(o)
                for _ in range(int(w[1])):
                    for l2 in L:
                        if l2.startswith('OBJECT'): break
                    obj(l2.split()[1], R, t, groups + [o['name']])
                return
    for line in L:
        if line.startswith('MATERIAL'):
            w = line.split(); i = w.index('rgb'); mats.append([float(x) for x in w[i + 1:i + 4]])
        elif line.startswith('OBJECT'):
            obj(line.split()[1], np.eye(3), np.zeros(3), [])
    return objs, mats

# AC file (x aft, y up, z left) -> working axes (x right, y forward, z up)
def conv_ac(p): return np.stack([-p[..., 2], -p[..., 0], p[..., 1]], -1)
# FlightGear XML (x aft, y right, z up) -> working axes
def conv_fg(p): p = np.asarray(p, float); return np.array([p[1], -p[0], p[2]])

SKIP = ('fueldoor', 'light', 'beacon', 'strobe', 'blah', 'gearlight', 'internalflame')
def classify(o):
    n, g = o['name'].lower(), ' '.join(o['groups']).lower()
    if n.startswith(SKIP) or n.startswith('mesh2') and len(o['faces']) <= 2: return None, None
    part = 'body'
    for prefix, p in (('elevator.l', 'canardLeft'), ('elevator.r', 'canardRight'), ('rudder', 'rudder'), ('speedbrake', 'airbrake'),
                      ('canopyglass', 'canopy'), ('canopyframe', 'canopy'), ('slat.l', 'slatLeft'), ('slat.r', 'slatRight'),
                      ('flaperon.l', 'fOutL'), ('flaperon1.l', 'fInL'), ('flaperon.r', 'fOutR'), ('flaperon1.r', 'fInR'),
                      ('geardoor1.l', 'door1L'), ('geardoor2.l', 'door2L'), ('geardoor1.r', 'door1R'), ('geardoor2.r', 'door2R'),
                      ('nosegeardoor', 'noseDoor'), ('hook.', 'tailHook'), ('externalflame', 'flame')):
        if n.startswith(prefix): part = p
    if n == 'canopyglass.fornt': part = 'body'
    for key, p in (('gear.l', 'leftGear'), ('gear.r', 'rightGear'), ('gear.nose', 'noseGear')):
        if key in g or key == n: part = p
    if part == 'body':
        for pre, p in (('gear1.l', 'leftGear'), ('gear1.r', 'rightGear'), ('nosege', 'noseGear'), ('nosewheel', 'noseGear')):
            if n.startswith(pre) and 'door' not in n: part = p
    if n.startswith(('canopyglass', 'glasshud')): cls = 'glass'
    elif part == 'flame': cls = 'flame'
    elif part.endswith('Gear'): cls = 'tyre' if 'wheel' in n and len(o['faces']) > 500 else 'gear'
    elif any(k in g for k in ('cockpit', 'eject')) or n.startswith(('seat', 'can.rear', 'base.panel', 'upper.cockpit', 'rearcockpit')): cls = 'interior'
    elif 'engine' in g and n.startswith(('mesh', 'apu.engine')) and o['P'][:, 0].mean() > 11.5: cls = 'metal'
    else: cls = 'skin'
    return part, cls

tris = []   # (part, class, corners 3x3, normals 3x3)
def add(o, part, cls, offset=np.zeros(3)):
    P = conv_ac(o['P']) + offset
    F = np.array([f[:3] for f in o['faces']])
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    fn /= np.linalg.norm(fn, axis=1)[:, None] + 1e-12
    around = [[] for _ in P]
    for i, f in enumerate(F):
        for v in f: around[v].append(i)
    for i, f in enumerate(F):
        nr = []
        for v in f:
            near = fn[around[v]]; s = near[near @ fn[i] > .7].sum(0)
            nr.append(s / (np.linalg.norm(s) + 1e-12))
        tris.append((part, cls, P[f], np.array(nr)))

for o in read_ac(SRC + 'Models/typhoon.ac')[0]:
    part, cls = classify(o)
    if part and part != 'flame': add(o, part, 'interior_mp' if cls == 'interior' else cls)

def verts(part): return np.vstack([t[2] for t in tris if t[0] == part])
# origin: main wheels 1 m aft of the centre, tyres 2 m below it (what the flight model expects)
left, right, nose = verts('leftGear'), verts('rightGear'), verts('noseGear')
low = lambda V: V[V[:, 2] < V[:, 2].min() + .03].mean(0)
L0, R0, N0 = low(left), low(right), low(nose)
shift = np.array([0, -1 - (L0[1] + R0[1]) / 2, -2 - (L0[2] + R0[2]) / 2])
tris = [(p, c, v + shift, n) for p, c, v, n in tris]
L0, R0, N0 = L0 + shift, R0 + shift, N0 + shift
allv = np.vstack([t[2] for t in tris])
print('size x,y,z', (allv.max(0) - allv.min(0)).round(2), 'wheels', L0.round(2), R0.round(2), N0.round(2))


# ---------- geometry repairs ----------
def clip_box(sel, lo, hi):
    """cut an axis-aligned box out of the triangles chosen by sel"""
    global tris
    planes = [(k, 1, lo[k]) for k in range(3)] + [(k, -1, hi[k]) for k in range(3)]; new = []; cut = 0
    for p, c, v, n in tris:
        if not sel(p, c, v) or (v.max(0) <= lo).any() or (v.min(0) >= hi).any(): new.append((p, c, v, n)); continue
        cur = [np.r_[v[k], n[k]] for k in range(3)]; keep = []
        for k, s_, d in planes:
            a, b = [], []
            for i in range(len(cur)):
                x, y = cur[i], cur[(i + 1) % len(cur)]; fx, fy = s_ * (x[k] - d), s_ * (y[k] - d); (a if fx >= 0 else b).append(x)
                if (fx >= 0) != (fy >= 0): m = x + (y - x) * fx / (fx - fy); a.append(m); b.append(m)
            if len(b) > 2: keep.append(b)
            cur = a
            if len(cur) < 3: break
        if len(cur) >= 3: cut += 1
        else: new.append((p, c, v, n)); continue
        for q in keep:
            for i in range(1, len(q) - 1):
                t = np.array([q[0], q[i], q[i + 1]])
                if np.linalg.norm(np.cross(t[1, :3] - t[0, :3], t[2, :3] - t[0, :3])) > 1e-9: new.append((p, c, t[:, :3], t[:, 3:]))
    tris = new; return cut
def quad(part, cls, *c):
    c = np.array(c, float); n = np.cross(c[1] - c[0], c[2] - c[0]); n /= np.linalg.norm(n)
    for t in ((0, 1, 2), (0, 2, 3)): tris.append((part, cls, c[list(t)], np.array([n] * 3)))
def room(cls, lo, hi, faces):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    F = {'top': [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], 'left': [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
         'right': [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)], 'back': [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
         'front': [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]}
    for f in faces: quad('body', cls, *F[f])
is_body = lambda p, c, v: p == 'body' and c == 'skin'
# nose bay: the original had solid skin behind the door
print('nose bay cut', clip_box(is_body, (-.178, 1.5, -.85), (.178, 3.235, -.08)))
room('metal', (-.178, 1.5, -.735), (.178, 3.235, -.08), ('top', 'left', 'right', 'back', 'front'))
# main bays: widen inwards so the wheels clear the skin, and widen the inner doors to match
INNER = .13
for s_ in (-1, 1):
    a, b = sorted((s_ * INNER, s_ * .475))
    print('main bay cut', clip_box(is_body, (a, -1.025, -.85), (b, -.205, -.05)))
    room('metal', (a, -1.025, -.725), (b, -.205, -.14), ('top', 'back', 'front', 'left' if s_ > 0 else 'right'))
def widen(v, part):
    v = v.copy(); m = np.abs(v[:, 0]) < .60; v[m, 0] = np.sign(v[m, 0]) * (INNER + .01 + (np.abs(v[m, 0]) - np.abs(DOOR_IN[part])) * 1.0); return v
DOOR_IN = {p: np.abs(np.vstack([t[2] for t in tris if t[0] == p])[:, 0]).min() for p in ('door2L', 'door2R')}
tris = [(p, c, widen(v, p) if p in DOOR_IN else v, n) for p, c, v, n in tris]
# refuelling probe cover: close the hole with one smooth panel
LOOP = np.array([[.541,5.651,.63],[.498,5.94,.629],[.472,6.075,.629],[.426,6.256,.642],[.396,6.343,.651],[.384,6.388,.662],[.368,6.408,.681],[.353,6.407,.701],
                 [.332,6.379,.725],[.329,6.172,.778],[.366,5.932,.811],[.439,5.567,.823],[.483,5.322,.814],[.547,5.321,.737],[.585,5.32,.638],[.571,5.427,.634]])
SK = [(v, n) for p, c, v, n in tris if p == 'body' and c == 'skin' and .2 < v[:, 0].mean() < .8 and 4.8 < v[:, 1].mean() < 6.9 and v[:, 2].mean() > .3]
def skin_normal(p):
    s_ = np.zeros(3)
    for v, n in SK:
        d = np.linalg.norm(v - p, axis=1).min()
        if d < .12: f = np.cross(v[1] - v[0], v[2] - v[0]); f = f if f[0] > 0 else -f; s_ += f / (np.linalg.norm(f) + 1e-12) * np.linalg.norm(f) ** .5 / (d + .02)
    return s_ / np.linalg.norm(s_)
LN = np.array([skin_normal(p) for p in LOOP]); poly = list(range(len(LOOP))); L2 = LOOP[:, 1:]
area = sum(L2[i][0] * L2[(i + 1) % len(L2)][1] - L2[(i + 1) % len(L2)][0] * L2[i][1] for i in range(len(L2)))
if area < 0: poly = poly[::-1]
cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
while len(poly) > 2:
    best = None
    for i in range(len(poly)):
        a, b, c = poly[i - 1], poly[i], poly[(i + 1) % len(poly)]
        if cr(L2[a], L2[b], L2[c]) <= 1e-9: continue
        if any(min(cr(L2[a], L2[b], L2[k]), cr(L2[b], L2[c], L2[k]), cr(L2[c], L2[a], L2[k])) >= 0 for k in poly if k not in (a, b, c)): continue
        d = np.linalg.norm(L2[a] - L2[c])
        if best is None or d < best[0]: best = (d, i, (a, b, c))
    if best is None: break
    t = list(best[2]); tris.append(('body', 'skin', LOOP[t], LN[t])); poly.pop(best[1])
print('probe panel left over', len(poly) - 2 if len(poly) > 2 else 0)
# the airbrake was two skins in the same place: give it thickness so they do not flicker
tris = [(p, c, v - [0, 0, .014] if p == 'airbrake' and np.cross(v[1] - v[0], v[2] - v[0])[2] < 0 else v, n) for p, c, v, n in tris]
# gear legs: raise the main pivots so the stowed legs clear the outer doors (see H below)
LIFT = .075
# ---------- airbrake jack ----------
AB_ANGLE = 58
AB_P = conv_fg((6.415, 0, .999)) + shift
JA, JB = np.array([0, 1.36, 1.165]), np.array([0, 2.02, 1.15])       # rod end on the panel, foot in the bay
def cyl(part, p, q, r, cls, k=14):
    p, q = np.array(p, float), np.array(q, float); d = (q - p) / np.linalg.norm(q - p); a = np.cross(d, [1., 0, 0] if abs(d[0]) < .9 else [0, 0, 1.]); a /= np.linalg.norm(a); b = np.cross(d, a)
    e = [np.cos(t) * a + np.sin(t) * b for t in np.arange(k + 1) * 2 * np.pi / k]
    for i in range(k):
        u, w = e[i], e[i + 1]
        for T_, N_ in (((p + u * r, p + w * r, q + w * r), (u, w, w)), ((p + u * r, q + w * r, q + u * r), (u, w, u)), ((p, p + w * r, p + u * r), (-d,) * 3), ((q, q + u * r, q + w * r), (d,) * 3)):
            tris.append((part, cls, np.array(T_), np.array(N_)))
jd = (JA - JB) / np.linalg.norm(JA - JB); JL = np.linalg.norm(JA - JB)
cyl('airbrakeJack', JB, JB + jd * JL * .84, .034, 'gear'); cyl('airbrakeJack', JB + jd * JL * .78, JB + jd * JL * .86, .040, 'metal'); cyl('airbrakeJack', JB - [.05, 0, 0], JB + [.05, 0, 0], .022, 'metal')
cyl('airbrakeRod', JA, JA - jd * JL * .86, .020, 'chrome'); cyl('airbrakeRod', JA - [.05, 0, 0], JA + [.05, 0, 0], .020, 'metal')
def jack_angles(t):
    a = -math.radians(AB_ANGLE) * t; v = JA - AB_P; A2 = AB_P + [0, v[1] * math.cos(a) - v[2] * math.sin(a), v[1] * math.sin(a) + v[2] * math.cos(a)]
    g_ = lambda d: math.degrees(math.atan2(d[2], d[1])) % 360
    psi = g_(A2 - JB) - g_(JA - JB); return psi, psi + AB_ANGLE * t, np.linalg.norm(A2 - JB)
print('jack', [tuple(round(k, 1) if i < 2 else round(k, 2) for i, k in enumerate(jack_angles(t))) for t in (0, 1/3, .5, 2/3, 1)], 'stowed', round(JL, 2))
import math
# ---------- cockpit: original FlightGear panels and buttons, plus new displays, dials and switches ----------
from PIL import ImageFont
INS = SRC + 'Models/Instruments/'
CA = 2048
atlas = Image.new('RGB', (CA, CA), (20, 21, 23)); cd = ImageDraw.Draw(atlas)
def fnt(s, bold=True):
    try: return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', s)
    except OSError: return ImageFont.load_default()
SHEETS = {'upl1-onoff2.png': (0, 0, 1024), 'ulp1-off2.png': (1024, 0, 1024), 'extrabuttons.png': (0, 1024, 384),
          'mfd-symbols.png': (384, 1024, 128), 'gris-rayas.png': (384, 1152, 128)}
for f, (x, y, s) in SHEETS.items():
    im = np.array(Image.open(INS + f).convert('RGB').resize((s, s), Image.LANCZOS)).astype(int)
    if 'onoff2' in f or 'off2' in f:                    # light grey surround -> the dark grey of the real panel
        m = (np.ptp(im, axis=2) < 22) & (im.min(2) > 118) & (im.max(2) < 205)
        solid_ = np.array(Image.fromarray(m).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(9))) & m
        im[solid_] = im[solid_] * 0 + [47, 49, 52]
    atlas.paste(Image.fromarray(im.astype('u1')), (x, y))
swatches = {}
def swatch(rgb):
    rgb = tuple(int(c) for c in rgb)
    if rgb not in swatches:
        k = len(swatches); x, y = 384 + 16 * (k % 8), 1280 + 16 * (k // 8); swatches[rgb] = (x, y)
        assert k < 64; cd.rectangle([x, y, x + 15, y + 15], fill=rgb)
    x, y = swatches[rgb]; return np.array([(x + 8) / CA, (y + 8) / CA])
DARK, PANEL, TUB, CASE, KEY, BLACK, OLIVE, YELLOW, WHITE, RED = ((40, 42, 45), (60, 63, 67), (112, 117, 121), (148, 152, 155), (34, 40, 45),
                                                    (14, 14, 15), (86, 90, 52), (226, 178, 30), (225, 228, 228), (170, 34, 30))
GREEN, CYAN = (70, 255, 120), (90, 210, 255)
cuv = {}
def ctri(part, V, N, UV, cls='cockpit'):
    tris.append((part, cls, np.asarray(V, float), np.asarray(N, float))); cuv[len(tris) - 1] = np.asarray(UV, float)
def read_ac_uv(path):
    """like read_ac, but keeps textures and texture coordinates"""
    objs, _ = read_ac(path); out = {}
    ref, kind = None, 0
    recs = []
    for line in open(path, errors='ignore'):
        w = line.split()
        if not w: continue
        if w[0] == 'OBJECT': rec = {'tex': None, 'name': '', 'uv': []}; recs.append(rec)
        elif w[0] == 'name': rec['name'] = line.split('"')[1]
        elif w[0] == 'texture': rec['tex'] = line.split('"')[1]
        elif w[0] == 'SURF': kind = int(w[1], 16) & 15; ref = None
        elif w[0] == 'refs': ref = [int(w[1]), []]
        elif ref and len(w) == 3 and len(ref[1]) < ref[0]:
            ref[1].append((float(w[1]), 1 - float(w[2])))
            if len(ref[1]) == ref[0] and kind == 0: rec['uv'] += [(ref[1][0], ref[1][i], ref[1][i + 1]) for i in range(1, ref[0] - 1)]
    recs = [r for r in recs if r['uv']]
    assert len(recs) == len(objs) and all(r['name'] == o['name'] and len(r['uv']) == len(o['faces']) for r, o in zip(recs, objs))
    for r, o in zip(recs, objs): o['tex'], o['uv'] = r['tex'], np.array(r['uv'])
    return objs
def colour(o, mrgb):
    n, t = o['name'], o['tex']
    if n.startswith('Seat'): return OLIVE if n in ('Seat1',) else DARK
    if n in ('Midm.base', 'Base.Panel.Up', 'MIDS.base', 'MIDS.upper', 'Sup.L', 'Sup.R', 'Caja.R_0') or 'Upper' in n: return DARK
    if n in ('Teclas.L', 'Pant.L'): return KEY
    if n.startswith(('man.', 'stick', 'Gear.stick', 'pedal1', 'CPT')): return (150, 34, 30) if mrgb[0] > .7 and mrgb[1] < .3 else (30, 31, 33)
    if n.startswith('canopyframe') or n in ('fuselage.001_0_1',): return (26, 27, 29)
    if t == 'gris.png' and n.startswith('Cube.0') and o.get('file') == 'mfd2.ac': return CASE
    if t in ('gris02.png',): return (22, 23, 25)
    if t == 'azul.png': return KEY
    if t == 'amarillo.png': return YELLOW
    if t in ('gris-claro.png',): return (92, 96, 100)
    if t in ('gris-1.png', 'gris-2.png', 'gris01.png', 'gris03.png'): return PANEL
    if t == 'rojo.png': return RED
    lum = np.mean(mrgb); return TUB if lum > .4 else PANEL if lum > .2 else (24, 25, 27)
DROP = ('numbers.png', 'pfd-1.png', 'symbols.png')
def part_of(n, f):
    if f == 'stick2.ac': return 'flightStick'
    if n.startswith('man.') and '001' not in n: return 'throttle'
    if n.startswith('Gear.status.on'): return 'gearGreens'
    if n == 'Hook.on': return 'hookLight'
    if n.startswith('canopyframe'): return 'canopy'
    return 'body'
placed = {}
def add_cockpit(path, offset=(0, 0, 0), only=None):
    f = os.path.basename(path); _, mats = read_ac(path)
    for o in read_ac_uv(path):
        n = o['name']; o['file'] = f
        if only and not only(o): continue
        if o['tex'] in DROP or (n.endswith('.on') and n != 'Hook.on') or '.on.' in n and not n.startswith('Gear.status.on'): continue
        part = part_of(n, f)
        lift = np.array([0, -.0006, .0003]) if part in ('gearGreens', 'hookLight') else 0
        P = conv_ac(o['P']) + conv_fg(offset) + shift + lift
        F = np.array([q[:3] for q in o['faces']]); start = len(tris)
        fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1)[:, None] + 1e-12
        around = [[] for _ in P]
        for i, q in enumerate(F):
            for v in q: around[v].append(i)
        for i, q in enumerate(F):
            nr = []
            for v in q:
                near = fn[around[v]]; s = near[near @ fn[i] > .75].sum(0); nr.append(s / (np.linalg.norm(s) + 1e-12))
            if o['tex'] in SHEETS:
                x, y, s = SHEETS[o['tex']]; t = (np.array([x, y]) + np.clip(o['uv'][i], 0, 1) * s) / CA
            elif n.startswith('Eject'):
                t = np.tile(swatch(YELLOW if int((math.atan2(P[q].mean(0)[0], P[q].mean(0)[2] - .54) + 7) / .33) % 2 else BLACK), (3, 1))
            else: t = np.tile(swatch(colour(o, mats[o['faces'][i][3]])), (3, 1))
            ctri(part, P[q], nr, t)
        placed.setdefault(n, []).append((start, len(tris)))

add_cockpit(SRC + 'Models/typhoon.ac', only=lambda o: classify(o)[1] == 'interior' or o['name'] == 'canopyframe')
for f, off in (('cockpit.ac', (0, 0, 0)), ('mfd2.ac', (0, 0, 0)), ('power.ac', (0, 0, 0)), ('stick2.ac', (3.72, 0, .57)),
               ('pedals.ac', (3.4742, 0, .5)), ('mids-panel.ac', (0, 0, 0))): add_cockpit(INS + f, off)

# --- small modelling helpers
def solid(part, V, faces, rgb, cls='cockpit'):
    V = np.asarray(V, float); c = V.mean(0)
    for q in faces:
        for a, b, d in [(q[0], q[k], q[k + 1]) for k in range(1, len(q) - 1)]:
            n = np.cross(V[b] - V[a], V[d] - V[a]); ln = np.linalg.norm(n)
            if ln < 1e-12: continue
            n /= ln; t = [a, b, d]
            if n @ (V[t].mean(0) - c) < 0: n = -n; t = [a, d, b]
            ctri(part, V[t], [n] * 3, np.tile(swatch(rgb), (3, 1)), cls)
def frame(n):
    n = n / np.linalg.norm(n); a = np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [0, 1., 0]); a /= np.linalg.norm(a); return a, np.cross(n, a), n
def tube(part, p, q, r, rgb, r2=None, k=10, cls='cockpit'):
    p, q = np.asarray(p, float), np.asarray(q, float); a, b, _ = frame(q - p); r2 = r if r2 is None else r2
    an = np.arange(k) * 2 * np.pi / k; ring = np.cos(an)[:, None] * a + np.sin(an)[:, None] * b
    V = np.vstack([p + ring * r, q + ring * r2])
    solid(part, V, [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)] + [list(range(k)), list(range(k, 2 * k))], rgb, cls)
def picture(part, corners, box, cls='screens', grid=1):
    """textured quad; corners: top-left, top-right, bottom-right, bottom-left as the pilot sees it"""
    c = np.asarray(corners, float); x, y, w, h = box
    uvq = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) / CA
    n = np.cross(c[3] - c[0], c[1] - c[0]); n /= np.linalg.norm(n)
    for t in ((0, 1, 2), (0, 2, 3)): ctri(part, c[list(t)], [n] * 3, uvq[list(t)], cls)
cock = [i for i in cuv]
CV = np.array([tris[i][2] for i in cock if tris[i][0] == 'body'])
def ray(o, d):
    o, d = np.asarray(o, float), np.asarray(d, float); e1, e2 = CV[:, 1] - CV[:, 0], CV[:, 2] - CV[:, 0]
    h = np.cross(d, e2); a = (e1 * h).sum(1); ok = np.abs(a) > 1e-12; f = np.where(ok, 1 / np.where(ok, a, 1), 0); s = o - CV[:, 0]
    u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (q @ d); t = f * (e2 * q).sum(1)
    m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
    return o + d * t[m].min() if m.any() else None

# --- the three main displays: find each screen in the original bezel, then draw on it
def dial(cx, cy, r, title, marks, a0, a1, unit='', col=CYAN):
    cd.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=3)
    for k, m in enumerate(marks):
        a = math.radians(a0 + (a1 - a0) * k / (len(marks) - 1)); s, c = math.sin(a), -math.cos(a)
        cd.line([cx + s * r * .86, cy + c * r * .86, cx + s * r, cy + c * r], fill=WHITE, width=3)
        if m != '': cd.text((cx + s * r * .68, cy + c * r * .68), str(m), fill=WHITE, font=fnt(max(11, int(r * .17))), anchor='mm')
    cd.text((cx, cy + r * .38), title, fill=GREEN, font=fnt(int(r * .2)), anchor='mm')
    if unit: cd.text((cx, cy + r * .58), unit, fill=(150, 160, 165), font=fnt(int(r * .14)), anchor='mm')
import math
SCR = {'L': (512, 1024), 'C': (960, 1024), 'R': (1408, 1024)}; Q = 448
for x, y in SCR.values(): cd.rectangle([x, y, x + Q - 1, y + Q - 1], fill=(5, 7, 10))
DIALS = []   # screen, centre fraction, radius fraction, node, length, colour
def gauge(scr, fx, fy, fr, node, *a, colour=WHITE, length=.8, **k):
    x, y = SCR[scr]; dial(x + fx * Q, y + fy * Q, fr * Q, *a, **k)
    for nd, ln in (node if isinstance(node, list) else [(node, length)]): DIALS.append((scr, fx, fy, fr * ln, nd, colour))
gauge('L', .27, .28, .21, 'needleSpeed', 'KIAS', [0, 100, 200, 300, 400, 500, 600, 700, 800], 0, 300, 'KT')
gauge('L', .73, .28, .21, [('needleAlt100', .85), ('needleAlt1000', .55)], 'ALT', list(range(10)) + [''], 0, 360, 'x100 FT')
gauge('L', .27, .75, .21, 'needleAoA', 'AoA', [-10, 0, 10, 20, 30], -60, 180, 'DEG', col=(255, 176, 0), colour=(255, 200, 60))
gauge('L', .73, .75, .21, 'needleClimb', 'V/S', [-6, -4, -2, 0, 2, 4, 6], -240, 60, 'x1000 FPM')
gauge('R', .27, .33, .2, 'needleNL1', 'NL', [0, 20, 40, 60, 80, 100], 0, 270, 'LEFT %')
gauge('R', .73, .33, .2, 'needleNL2', 'NL', [0, 20, 40, 60, 80, 100], 0, 270, 'RIGHT %')
gauge('R', .27, .78, .18, 'needleTBT1', 'TBT', [0, 2, 4, 6, 8, 10], 0, 270, 'LEFT')
gauge('R', .73, .78, .18, 'needleTBT2', 'TBT', [0, 2, 4, 6, 8, 10], 0, 270, 'RIGHT')
x, y = SCR['R']; cd.text((x + Q / 2, y + 24), 'ENGINES', fill=GREEN, font=fnt(22), anchor='mm')
x, y = SCR['C']; cx, cy = x + Q // 2, y + Q // 2 + 14
for r in (70, 118): cd.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(40, 70, 90), width=2)
cd.text((x + 14, y + 12), 'HSI', fill=GREEN, font=fnt(22)); cd.text((x + Q - 14, y + 12), 'HDG UP', fill=(150, 160, 165), font=fnt(16), anchor='ra')
rose = (512, 1472, 320); rx, ry, rs = rose; rc = rs / 2
cd.rectangle([rx, ry, rx + rs, ry + rs], fill=(5, 7, 10)); cd.ellipse([rx + 3, ry + 3, rx + rs - 3, ry + rs - 3], outline=CYAN, width=3)
for h in range(0, 360, 5):
    a = math.radians(h); s, c = math.sin(a), -math.cos(a); l = 18 if h % 30 == 0 else 13 if h % 10 == 0 else 7
    cd.line([rx + rc + s * (rc - 4), ry + rc + c * (rc - 4), rx + rc + s * (rc - 4 - l), ry + rc + c * (rc - 4 - l)], fill=WHITE, width=3 if l > 10 else 2)
    if h % 30 == 0:
        im = Image.new('L', (44, 30)); ImageDraw.Draw(im).text((22, 15), {0: 'N', 90: 'E', 180: 'S', 270: 'W'}.get(h, str(h // 10)), fill=255, font=fnt(22), anchor='mm')
        im = im.rotate(-h, expand=True, resample=Image.BICUBIC); px, py = rx + rc + s * (rc - 38), ry + rc + c * (rc - 38)
        atlas.paste((255, 214, 90) if h % 90 == 0 else WHITE, (int(px - im.width / 2), int(py - im.height / 2)), im)
def screen_quad(name):
    best = None
    for a, b in placed[name]:
        idx = range(a, b); areas = {}
        V = np.array([tris[i][2] for i in idx]); ar = np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1); big = V[ar > ar.max() * .6].reshape(-1, 3)
    lo, hi = big.min(0), big.max(0)
    fit = np.linalg.lstsq(np.c_[big[:, [0, 2]], np.ones(len(big))], big[:, 1], rcond=None)[0]
    pt = lambda px, pz: np.array([px, fit @ [px, pz, 1], pz])
    c = [pt(lo[0], hi[2]), pt(hi[0], hi[2]), pt(hi[0], lo[2]), pt(lo[0], lo[2])]
    n = np.cross(c[3] - c[0], c[1] - c[0]); n /= np.linalg.norm(n); n = n if n[1] < 0 else -n
    return np.array(c), n
SQ = {}
H_EXTRA = {}
NEEDLES = []
def on_screen(s, fx, fy, off):
    c, n = SQ[s]; return c[0] + (c[1] - c[0]) * fx + (c[3] - c[0]) * fy + n * off
for s, name in (('L', 'Circle.006'), ('C', 'Circle.005'), ('R', 'Circle.002')):
    c, n = screen_quad(name); w, h = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0]); m = c.mean(0); k = min(w, h) * .97
    ex, ey = (c[1] - c[0]) / w, (c[3] - c[0]) / h
    c = np.array([m - ex * k / 2 - ey * k / 2, m + ex * k / 2 - ey * k / 2, m + ex * k / 2 + ey * k / 2, m - ex * k / 2 + ey * k / 2])
    SQ[s] = (c, n); picture('body', c + n * .0012, (*SCR[s], Q, Q))
    print('screen', s, c.mean(0).round(3), 'size', round(k, 3), 'normal', n.round(2))
def flat_part(node, s, fx, fy, shape, box=None, rgb=None, off=.002):
    """a part that spins in the plane of a display"""
    c, n = SQ[s]; size = np.linalg.norm(c[1] - c[0]); ex, up = (c[1] - c[0]) / size, (c[0] - c[3]) / np.linalg.norm(c[0] - c[3]); o = on_screen(s, fx, fy, off)
    H_EXTRA[node] = (o, -n, 1, 'Z')
    if box:
        r = shape * size; picture(node, [o - ex * r + up * r, o + ex * r + up * r, o + ex * r - up * r, o - ex * r - up * r], box)
    else:
        P = [o + (ex * a + up * b) * size for a, b in shape]
        for k in range(1, len(P) - 1): ctri(node, [P[0], P[k], P[k + 1]], [n] * 3, np.tile(swatch(rgb), (3, 1)), 'screens')
for k, (s, fx, fy, ln, node, col) in enumerate(DIALS):
    flat_part(node, s, fx, fy, [(-.011, -.02), (.011, -.02), (.003, ln), (-.003, ln)], rgb=col, off=.0022 + .0004 * ('1000' in node))
flat_part('compassRose', 'C', .5, .53, .36, box=(rx, ry, rs, rs), off=.0018)
c_, n_ = SQ['C']; size = np.linalg.norm(c_[1] - c_[0]); ex, up = (c_[1] - c_[0]) / size, (c_[0] - c_[3]) / np.linalg.norm(c_[0] - c_[3]); o = on_screen('C', .5, .53, .0026)
for sh, col in (([(-.004, -.05), (.004, -.05), (.004, .05), (-.004, .05)], (255, 214, 90)), ([(-.045, .004), (.045, .004), (.045, .013), (-.045, .013)], (255, 214, 90)),
                ([(-.018, .40), (.018, .40), (0, .365)], (255, 214, 90))):
    P = [o + (ex * a + up * b) * size for a, b in sh]
    for k in range(1, len(P) - 1): ctri('body', [P[0], P[k], P[k + 1]], [n_] * 3, np.tile(swatch(col), (3, 1)), 'screens')

# --- standby attitude ball, top right, in the place of the original little dial
bx, by, bw, bh = 832, 1472, 320, 160
cd.rectangle([bx, by, bx + bw, by + bh // 2], fill=(59, 120, 201)); cd.rectangle([bx, by + bh // 2, bx + bw, by + bh], fill=(122, 78, 42))
cd.line([bx, by + bh // 2, bx + bw, by + bh // 2], fill=WHITE, width=3)
for p in range(-60, 61, 10):
    if p: yy = by + bh / 2 - p / 90 * bh / 2; w = 14 if p % 30 == 0 else 8; cd.line([bx + bw / 2 - w, yy, bx + bw / 2 + w, yy], fill=WHITE, width=2)
hit = ray([.13, 4.4, 1.107], [0, 1, 0]); fc = np.array([.13, 5.112, 1.107]); print('standby face', fc.round(3))
solid('body', [fc + [a, d, b] for d in (0, .004) for a, b in ((-.034, -.034), (.034, -.034), (.034, .034), (-.034, .034))], [[0, 1, 2, 3], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], (30, 32, 34))
rb = .026; bc = fc + [0, .010, 0]
for i in range(12):
    for j in range(24):
        g_ = []
        for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
            la, lo_ = math.pi / 2 - a * math.pi / 12, (b / 24 - .5) * 2 * math.pi
            d = np.array([math.cos(la) * math.sin(lo_), -math.cos(la) * math.cos(lo_), math.sin(la)]); g_.append((bc + d * rb, d, ((bx + 1 + (b / 24) * (bw - 2)) / CA, (by + 1 + a / 12 * (bh - 2)) / CA)))
        for t in ((0, 1, 2), (0, 2, 3)): ctri('ballPitch', [g_[k][0] for k in t], [g_[k][1] for k in t], [g_[k][2] for k in t], 'screens')
H_EXTRA['ballRoll'] = (bc, np.array([0, 1., 0]), 1, 'Z'); H_EXTRA['ballPitch'] = (bc, np.array([1., 0, 0]), 1, 'X')
for k in range(24):      # bezel ring
    a, b = 2 * math.pi * k / 24, 2 * math.pi * (k + 1) / 24; q = lambda t, r, d: fc + [math.sin(t) * r, d, math.cos(t) * r]
    solid('body', [q(a, .0235, -.016), q(b, .0235, -.016), q(b, .031, -.016), q(a, .031, -.016), q(a, .0235, 0), q(b, .0235, 0), q(b, .031, 0), q(a, .031, 0)],
          [[0, 1, 2, 3], [0, 1, 5, 4], [2, 3, 7, 6]], BLACK)
solid('body', [fc + [-.014, -.018, -.001], fc + [.014, -.018, -.001], fc + [.014, -.018, .001], fc + [-.014, -.018, .001], fc + [0, -.0175, 0]], [[0, 1, 2, 3]], (255, 214, 90), 'screens')

# --- text screens: warning panel, head-up panel readout, keypad readout
def remap(name, box, cls='screens'):
    for a, b in placed.get(name, []):
        V = np.array([tris[i][2] for i in range(a, b)]); lo, hi = V.reshape(-1, 3).min(0), V.reshape(-1, 3).max(0)
        for i in range(a, b):
            p = tris[i][2]; u = (p[:, 0] - lo[0]) / (hi[0] - lo[0]); v = 1 - (p[:, 2] - lo[2]) / (hi[2] - lo[2])
            cuv[i] = np.c_[(box[0] + u * box[2]) / CA, (box[1] + v * box[3]) / CA]; tris[i] = (tris[i][0], cls, *tris[i][2:])
def text_screen(box, lines, size):
    x, y, w, h = box; cd.rectangle([x, y, x + w - 1, y + h - 1], fill=(6, 9, 8))
    for k, (t, c) in enumerate(lines): cd.text((x + 8, y + 6 + k * size * 1.35), t, fill=c, font=fnt(size))
AMB = (255, 176, 0)
text_screen((832, 1632, 320, 150), [('', GREEN), ('   STBY  COMMS 1', GREEN), ('   FUEL FWD REAR', GREEN), ('   RAD 1   RAD 2', AMB)], 21); remap('midsscreen', (832, 1632, 320, 150))
text_screen((832, 1782, 160, 160), [('DWP', WHITE), ('SYS OK', GREEN), ('HYD OK', GREEN), ('FUEL OK', GREEN)], 22); remap('Cube.007', (832, 1782, 160, 160)); remap('Cube.008_1', (832, 1782, 160, 160))
text_screen((992, 1782, 160, 100), [('MDE', AMB), ('READY', GREEN)], 28); remap('Pant.L', (992, 1782, 160, 100))

# --- side consoles and centre pedestal: labelled panels with real knobs, switches and buttons
def console(box, corners, rows, title):
    """corners as picture(); rows: list of (label, kind) lists; kinds: knob, switch, button, guard"""
    x, y, w, h = box; cd.rectangle([x, y, x + w - 1, y + h - 1], fill=(98, 103, 107)); c = np.asarray(corners, float)
    n = np.cross(c[3] - c[0], c[1] - c[0]); n /= np.linalg.norm(n); size = np.linalg.norm(c[1] - c[0])
    cd.text((x + w / 2, y + 12), title, fill=WHITE, font=fnt(16), anchor='mm'); H_ = (h - 26) / len(rows)
    for r, row in enumerate(rows):
        yy = y + 26 + r * H_; cd.rectangle([x + 5, yy + 2, x + w - 6, yy + H_ - 3], outline=(58, 62, 66), width=2)
        for k, (lab, kind) in enumerate(row):
            px, py = x + w * (k + .5) / len(row), yy + H_ * .58
            cd.text((px, yy + H_ * .2), lab, fill=WHITE, font=fnt(11), anchor='mm')
            if kind == 'guard':
                for s_ in range(-3, 4): cd.polygon([(px + s_ * 8 - 4, py + 13), (px + s_ * 8, py + 13), (px + s_ * 8 + 8, py - 13), (px + s_ * 8 + 4, py - 13)], fill=YELLOW)
            p = c[0] + (c[1] - c[0]) * (px - x) / w + (c[3] - c[0]) * (py - y) / h; e = (c[1] - c[0]) / size; f = (c[0] - c[3]) / np.linalg.norm(c[0] - c[3])
            if kind == 'knob':
                tube('body', p, p + n * .010, .0075, (34, 35, 37), .0065, 12); tip = p + n * .0102
                solid('body', [tip - e * .001, tip + e * .001, tip + e * .001 + f * .006, tip - e * .001 + f * .006, tip + n * .0004], [[0, 1, 2, 3]], WHITE)
            elif kind in ('switch', 'guard'):
                tube('body', p, p + n * .002, .0045, CASE, k=8); tube('body', p, p + n * .013 + f * .004, .0014, (200, 203, 205), .0024, 8)
            else:
                b_ = [p + e * a * .007 + f * b * .007 + n * d for d in (0, .004) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                solid('body', b_, [[4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], (24, 30, 34))
                t4 = [p + e * a * .0055 + f * b * .0055 + n * .0044 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; solid('body', t4 + [p], [[0, 1, 2, 3]], (60, 200, 150), 'screens')
    picture('body', c + n * .0008, box, 'cockpit')
def top_z(x, y): return ray([x, y, .735], [0, 0, -1])
K, SW, BT, GD = 'knob', 'switch', 'button', 'guard'
def lay(x0, x1, y0, y1):
    q = [top_z(a, b) for a, b in ((x0, y1), (x1, y1), (x1, y0), (x0, y0))]
    if any(p is None for p in q): print('no surface', x0, y0); return None
    g_ = [top_z(a, b) for a in np.linspace(x0, x1, 9) for b in np.linspace(y0, y1, 13)]; z = max(p[2] for p in g_ if p is not None) + .0008; q = [np.array([p[0], p[1], z]) for p in q]; print('console', [p.round(3).tolist() for p in q]); return q
left_, right_ = lay(-.455, -.335, 4.43, 4.62), lay(.335, .455, 4.40, 4.72)
right2 = lay(.335, .455, 4.73, 4.90)
if left_: console((0, 1420, 250, 400), left_, [[('TRIM', K), ('RUDDER', K), ('PITCH', K)], [('COMMS', K), ('TACAN', K), ('INTER', K)], [('LP COCK', GD), ('ENG', SW), ('CANOPY', GD)], [('ANTI-G', SW), ('OXY', SW), ('TEST', SW)]], 'FLIGHT CONTROL / COMMS')
if right_: console((250, 1420, 250, 620), right_, [[('APU', SW), ('BATT', SW), ('GEN L', SW), ('GEN R', SW)], [('HYD L', SW), ('HYD R', SW), ('PUMP', SW), ('PROBE', GD)], [('FUEL', K), ('XFER', K), ('DUMP', GD)], [('CABIN', K), ('TEMP', K), ('FLOW', K)], [('PANEL', K), ('FLOOD', K), ('STROBE', SW)], [('NAV', SW), ('TAXI', SW), ('FORM', SW), ('IFF', SW)]], 'SYSTEMS')
if right2: console((1152, 1740, 250, 300), right2, [[('ECS', K), ('DEMIST', K), ('SUIT', K)], [('GPWS', SW), ('LINS', SW), ('ECM', SW)], [('CIPHER', K), ('MODE', K), ('VOL', K)]], 'ENVIRONMENT')
eye0 = conv_fg((4.2, 0, 1.33)) + shift
ped = [ray([a, 4.6, b], [0, 1, 0]) for a, b in ((-.055, .80), (.055, .80), (.055, .715), (-.055, .715))]
print('pedestal', [None if p is None else p.round(3).tolist() for p in ped])
if all(p is not None for p in ped):
    console((1152, 1472, 256, 256), ped, [[('GND', BT), ('T/O', BT), ('NAV', BT)], [('A/A', BT), ('LDG', BT), ('RCVR', GD)], [('L-C', BT), ('DISP', K), ('C-R', BT)]], 'PHASE / DISPLAYS')
# --- head-up display frame around the original glass
for s in (-1, 1):
    tube('body', [s * .098, 5.02, 1.165], [s * .124, 5.075, 1.24], .005, DARK); tube('body', [s * .124, 5.075, 1.24], [s * .118, 5.11, 1.335], .004, DARK, .003)
arc = [np.array([math.sin(a) * .118, 5.11 + .015 * math.cos(a), 1.335 + .062 * math.cos(a)]) for a in np.linspace(-math.pi / 2, math.pi / 2, 13)]
for a, b in zip(arc, arc[1:]): tube('body', a, b, .003, DARK, k=6)
# --- throttle and stick pivots
H_EXTRA['throttle'] = (np.vstack([tris[i][2] for i in cuv if tris[i][0] == 'throttle']).mean(0) - [0, 0, .13], np.array([1., 0, 0]), 1, 'X')
H_EXTRA['gearGreens'] = H_EXTRA['hookLight'] = (np.zeros(3), np.array([1., 0, 0]), 1, 'X')


# ---------- new UV layout for the painted skin ----------
skin = [i for i, t in enumerate(tris) if t[1] == 'skin']
keys, parent = {}, {}
def find(x):
    while parent.setdefault(x, x) != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
tag = {}
for i in skin:
    part, _, v, _ = tris[i]
    n = np.cross(v[1] - v[0], v[2] - v[0]); ax = int(np.abs(n).argmax()); side = (part, ax, bool(n[ax] > 0))
    tag[i] = ax
    ids = [keys.setdefault(side + tuple(np.round(p, 3)), len(keys)) for p in v]
    for a in ids[1:]: parent[find(a)] = find(ids[0])
    keys[('t', i)] = ids[0]
charts = {}
for i in skin: charts.setdefault(find(keys[('t', i)]), []).append(i)
S, PAD = 4096, 5
def flat(v, ax, pos):   # whole-plane views: nose up from above/below, upright from the sides
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    if ax == 2: return np.stack([x if pos else -x, -y], -1)
    if ax == 0: return np.stack([y if pos else -y, -z], -1)
    return np.stack([-x if pos else x, -z], -1)
info = []
for c in charts.values():
    n = [np.cross(tris[i][2][1] - tris[i][2][0], tris[i][2][2] - tris[i][2][0]) for i in c]
    ax = tag[c[0]]; up = bool(sum(k[ax] for k in n) > 0)
    q = {i: flat(tris[i][2], ax, up) for i in c}
    allq = np.vstack(list(q.values()))
    info.append(dict(c=c, q=q, lo=allq.min(0), size=np.ptp(allq, axis=0), view=(ax, up), area=sum(np.linalg.norm(k) for k in n)))
# assemble each view; a piece hidden behind a bigger one goes to the loose pile instead
R = 40   # occupancy pixels per metre
views, loose = {}, []
for k in ((2, True), (2, False), (0, False), (0, True)):
    group = sorted([h for h in info if h['view'] == k], key=lambda h: -h['area'])
    lo = np.min([h['lo'] for h in group], 0); size = np.max([h['lo'] + h['size'] for h in group], 0) - lo
    taken = np.zeros((int(size[1] * R) + 3, int(size[0] * R) + 3), bool)
    placed = []
    for h in group:
        m = Image.new('1', (taken.shape[1], taken.shape[0])); dm = ImageDraw.Draw(m)
        for q in h['q'].values(): dm.polygon([tuple(p) for p in (q - lo) * R], fill=1)
        m = np.array(m)
        if h['area'] > .1 and (m & taken).sum() <= .12 * max(m.sum(), 1): taken |= m; placed.append(h)
        else: loose.append(h)
    views[k] = (lo, size, placed)
loose += [h for h in info if h['view'][0] == 1]
loose.sort(key=lambda h: -h['size'][1])
def layout(d):
    top, bot, lft, rgt = (views[k][1] * d + 2 * PAD for k in ((2, True), (2, False), (0, False), (0, True)))
    W2 = top[0] + bot[0]; y1 = max(top[1], bot[1])
    origin = {(2, True): (0, 0), (2, False): (top[0], 0), (0, False): (0, y1), (0, True): (0, y1 + lft[1])}
    bottom = y1 + lft[1] + rgt[1]
    if W2 > S or bottom > S or max(lft[0], rgt[0]) > S: return None
    free = [(W2, 0, S - W2, y1), (max(lft[0], rgt[0]), y1, S - max(lft[0], rgt[0]), S - y1), (0, bottom, max(lft[0], rgt[0]), S - bottom)]
    pos, r, x, y, row = [], 0, 0, 0, 0
    for h in loose:
        w, hh = np.ceil(h['size'] * d) + 2 * PAD
        while True:
            fx, fy, fw, fh = free[r]
            if x + w > fw: x, y, row = 0, y + row, 0
            if w <= fw and y + hh <= fh: break
            r, x, y, row = r + 1, 0, 0, 0
            if r == len(free): return None
        pos.append((fx + x, fy + y)); x += w; row = max(row, hh)
    return origin, pos
a, b = 20.0, 400.0
for _ in range(24):
    m = (a + b) / 2
    a, b = (m, b) if layout(m) else (a, m)
density = a; origin, pos = layout(a)
uv = {}
for k, (lo, size, placed) in views.items():
    for h in placed:
        for i, q in h['q'].items(): uv[i] = (q - lo) * density + np.array(origin[k]) + PAD
for h, p in zip(loose, pos):
    for i, q in h['q'].items(): uv[i] = (q - h['lo']) * density + np.array(p) + PAD
print('assembled pieces', sum(len(v[2]) for v in views.values()), 'loose', len(loose), 'pixels per metre', int(density))

# ---------- paint in 3D so lines stay continuous across charts ----------
img = np.zeros((S, S, 3), 'f4'); used = np.zeros((S, S), bool)
rng = np.random.default_rng(1)
noise = np.array(Image.fromarray((rng.random((256, 256)) * 255).astype('u1')).resize((S, S), Image.BICUBIC), 'f4') / 255 - .5
nose_y, tail_y = allv[:, 1].max(), allv[:, 1].min()
STATIONS = [nose_y - d for d in (2.0, 3.1, 4.3, 5.6, 6.7, 7.8, 9.0, 10.2, 11.4, 12.6, 13.6)]
def soft(d, w): return np.clip((w - np.abs(d)) * density + .5, 0, 1)
def paint(P, n):
    x, y, z = P[:, 0], P[:, 1], P[:, 2]; ax = np.abs(x); N0 = len(P)
    col = np.tile(np.array([138., 146., 154.]) * (1.0 if n[2] > -.35 else 1.07), (N0, 1))
    line, rivet = np.zeros(N0), np.zeros(N0); w = max(.0055, .6 / density)
    def L(d, on, k=1.): line[:] = np.maximum(line, soft(d, w) * on * k)
    def Rv(d, along, on): rivet[:] = np.maximum(rivet, soft(np.hypot(d, (np.mod(along, .09) - .045)), .0085) * on)
    wing = (ax > 1.4) & (z < .7)
    if cur_part == 'airbrake' and n[2] < -.2:
        col[:] = (182, 185, 178); L(np.mod(y + 3, .24) - .12, 1); col *= (1 - .3 * line)[:, None]; return col
    if cur_part.startswith(('door', 'noseDoor')) and n[2] > .4: col[:] = (186, 188, 182); return col
    bay = np.zeros(N0, bool)
    if cur_part == 'body':
        bay = (y > .28) & (y < 2.25) & (ax < .47) & (z > .8) & (n[2] > .3)                 # under the airbrake
    if bay.any():
        col[bay] = (176, 180, 172); L(np.mod(y + 3, .24) - .12, bay, .8); line[bay & ((ax > .44) | (y < .32) | (y > 2.2))] = 1.4
    for s in STATIONS:
        if abs(n[1]) < .8: L(y - s, ~wing & ~bay)
        Rv(np.abs(y - s) - .05, ax + z, ~wing & ~bay)
    for s in (1.9, 2.8, 3.7, 4.6): L(ax - s, wing); Rv(np.abs(ax - s) - .05, y, wing)
    for s in (-3.6, -2.4): L(y - s, wing & (ax < 4.2)); Rv(np.abs(y - s) - .05, ax, wing & (ax < 4.2))
    if abs(n[0]) > .6:
        for s in (-.15, .55): L(z - s, (ax < 1.6) & (y < nose_y - 2) & (y > tail_y + 2))
    if cur_part == 'body':
        if n[0] > .3:                                                                       # refuelling probe doors
            top = np.interp(y, [5.32, 5.57, 5.93, 6.17, 6.41], [.815, .822, .81, .776, .70]); box = (y > 5.33) & (y < 6.40) & (z > .632) & (z < top)
            line[box] = 0; rivet[box] = 0; near = (y > 5.32) & (y < 6.41) & (z > .62) & (z < top + .01)
            for d in (y - 5.33, y - 6.40, z - .632, z - top, y - 5.93): L(d, near)
        if n[2] < -.5:                                                                      # belly access panels
            for y0, y1, x0, x1 in ((-2.1, -1.75, .22, .42), (-2.7, -2.35, .5, .68), (-3.3, -3.0, .22, .40), (.5, .85, .3, .55), (1.0, 1.35, .62, .85), (-4.1, -3.8, .45, .62)):
                qx, qy = np.abs(ax - (x0 + x1) / 2) - (x1 - x0) / 2 + .04, np.abs(y - (y0 + y1) / 2) - (y1 - y0) / 2 + .04
                L(np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - .04, 1)
    if cur_part in ('body', 'canardLeft', 'canardRight'): pass
    rad = np.clip((y - (nose_y - 2.0)) * density + .5, 0, 1)[:, None]; col = col * (1 - rad) + np.array([164., 168., 166.]) * rad
    return col * (1 - .2 * rivet)[:, None] * (1 - .42 * line)[:, None]
def roundel(col, d, blue=(38, 58, 112), pale=(205, 205, 208), red=(165, 40, 48)):
    for r, c in ((.42, blue), (.28, pale), (.14, red)):
        a_ = np.clip((r - d) * density + .5, 0, 1)[:, None]; col[:] = col * (1 - a_) + np.array(c, float) * a_
for i in skin:
    part, _, v, _ = tris[i]; q = uv[i]
    x0, y0 = np.maximum(q.min(0).astype(int) - 2, 0); x1, y1 = np.minimum(q.max(0).astype(int) + 3, S)
    (ax_, ay), (bx, by), (cx, cy) = q
    den = (by - cy) * (ax_ - cx) + (cx - bx) * (ay - cy)
    if abs(den) < 1e-6: continue
    X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
    l1 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den
    l2 = ((cy - ay) * (X - cx) + (ax_ - cx) * (Y - cy)) / den
    l3 = 1 - l1 - l2
    tol = 1.2 / max(np.sqrt(abs(den)), 1)
    m = (l1 > -tol) & (l2 > -tol) & (l3 > -tol)
    if not m.any(): continue
    P = l1[m][:, None] * v[0] + l2[m][:, None] * v[1] + l3[m][:, None] * v[2]
    n = np.cross(v[1] - v[0], v[2] - v[0]); n = n / (np.linalg.norm(n) + 1e-12)
    cur_part = part
    col = paint(P, n)
    if part == 'body' and abs(n[0]) > .55 and np.abs(P[:, 0]).min() > .4:              # small roundels on the fuselage sides
        d = np.hypot(P[:, 1] - 2.45, P[:, 2] - .30) * 2.3
        roundel(col, d)
    if abs(n[2]) > .8:                                            # wing roundels
        for sx in (-3.55, 3.55):
            d = np.hypot(P[:, 0] - sx, P[:, 1] + 2.9)
            roundel(col, d)
    if abs(n[0]) > .8 and np.abs(P[:, 0]).max() < .35:            # fin flash
        fy, fz = P[:, 1] - (tail_y + 2.3), P[:, 2] - 1.95
        box = (np.abs(fz) < .2) & (np.abs(fy) < .36)
        col[box] = np.where((fy[box] > 0)[:, None], (165, 40, 48), (38, 58, 112))
    iy, ix = Y[m].astype(int), X[m].astype(int)
    img[iy, ix] = col + noise[iy, ix][:, None] * 5; used[iy, ix] = True
livery = Image.fromarray(np.clip(img, 0, 255).astype('u1'))
for _ in range(PAD):                                              # bleed edges into the padding
    grown = livery.filter(ImageFilter.MaxFilter(3))
    livery = Image.composite(livery, grown, Image.fromarray(used))
    used = np.array(Image.fromarray(used).filter(ImageFilter.MaxFilter(3)))
from PIL import ImageFont
lo_, _, _ = views[(2, True)]
def top_px(x, y): return tuple((np.array([x, -y]) - lo_) * density + np.array(origin[(2, True)]) + PAD)
dl = ImageDraw.Draw(livery)
try: font = ImageFont.truetype('DejaVuSans-Bold.ttf', max(10, int(.13 * density)))
except OSError: font = ImageFont.load_default()
for x, y in ((-3.0, -3.9), (3.0, -3.9), (-2.3, -1.2), (2.3, -1.2)):
    dl.text(top_px(x, y), 'NO STEP', fill=(62, 66, 72), font=font, anchor='mm')
for x, y in ((-1.0, 3.6), (1.0, 3.6)):
    cx, cy = top_px(x, y); r = .16 * density
    dl.polygon([(cx, cy - r), (cx - r, cy + r * .7), (cx + r, cy + r * .7)], outline=(150, 45, 45), width=3)
livery.save(OUT + 'typhoon_livery.png', optimize=True)
guide = Image.new('RGB', (S, S), 'black'); dr = ImageDraw.Draw(guide)
for i in skin: dr.polygon([tuple(p) for p in uv[i]], outline=(0, 255, 120))
guide.save(OUT + 'typhoon_uv_guide.png', optimize=True)

# ---------- hinges, taken from the authors' Typhoon.xml ----------
def unit(v): return v / np.linalg.norm(v)
def align(e, u):
    v, c = np.cross(e, u), e @ u
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K / (1 + c)
    qw = np.sqrt(max(0, 1 + np.trace(R))) / 2
    q = [(R[2, 1] - R[1, 2]) / (4 * qw), (R[0, 2] - R[2, 0]) / (4 * qw), (R[1, 0] - R[0, 1]) / (4 * qw), qw]
    return R, [float(k) for k in q]
BASIS = {'X': np.array([1., 0, 0]), 'Y': np.array([0., 0, 1]), 'Z': np.array([0., 1, 0])}
def hinge(center, axis, letter):
    a = conv_fg(axis); sign = 1 if a @ BASIS[letter] > 0 else -1
    return conv_fg(center) + shift, unit(a * sign), sign, letter
def span(part, c, axis):                     # pivot at the part's own side
    p, u, s, l = hinge(c, axis, 'X')
    p[0] = verts(part)[:, 0].mean() if part != 'airbrake' else 0
    return p, u, s, l
H = {
    'canardLeft': span('canardLeft', (2.954, 0, .222), (0, 1, 0)), 'canardRight': span('canardRight', (2.954, 0, .222), (0, 1, 0)),
    'fInL': hinge((12.18, -4.33, -.23), (0, 1, 0), 'X'), 'fOutL': hinge((12.18, -4.33, -.23), (0, 1, 0), 'X'),
    'fInR': hinge((12.18, 4.34, -.24), (0, 1, 0), 'X'), 'fOutR': hinge((12.18, 4.34, -.24), (0, 1, 0), 'X'),
    'slatLeft': hinge((9.32, -3.43, -.15), (3.896, -3.193, -.094), 'X'), 'slatRight': hinge((9.32, 3.43, -.15), (3.896, 3.193, -.094), 'X'),
    'rudder': hinge((15.259, 0, 3.25), (13.74 - 15.259, 0, .916 - 3.25), 'Y'),
    'airbrake': span('airbrake', (6.415, 0, .999), (0, 1, 0)), 'canopy': hinge((6.04, 0, 1.294), (0, 1, 0), 'X'),
    'tailHook': hinge((12.18, 0, -.5), (0, 1, 0), 'X'), 'flightStick': hinge((3.72, 0, .57), (0, 1, 0), 'X'),
    'leftGear': hinge((9.504, -1.923, -.272), (1, .3, 0), 'Z'), 'rightGear': hinge((9.504, 1.923, -.272), (-1, .3, 0), 'Z'),
    'noseGear': hinge((5.591, 0, -.614), (0, 1, 0), 'X'), 'noseDoor': hinge((6.581, .181, -.755), (1, 0, 0), 'Z'),
    'door1L': hinge((9.386, -2.157, -.329), (-1, 0, 0), 'Z'), 'door1R': hinge((9.386, 2.157, -.329), (1, 0, 0), 'Z'),
    'door2L': hinge((9.295, -.458, -.736), (1, 0, 0), 'Z'), 'door2R': hinge((9.295, .458, -.736), (-1, 0, 0), 'Z'),
}
for k_ in ('leftGear', 'rightGear'): H[k_] = (H[k_][0] + [0, 0, LIFT], *H[k_][1:])
for k_, s_ in (('door2L', -1), ('door2R', 1)): H[k_] = (np.array([s_ * INNER, H[k_][0][1], H[k_][0][2]]), *H[k_][1:])
H['airbrakeJack'] = (JB, BASIS['X'], 1, 'X'); H['airbrakeRod'] = (JA, BASIS['X'], 1, 'X'); H.update(H_EXTRA)
PARENT = {'airbrakeRod': 'airbrake', 'ballPitch': 'ballRoll'}
H['flame'] = (np.zeros(3), BASIS['X'], 1, 'X')
NAME = {'fInL': 'flaperonInLeft', 'fOutL': 'flaperonOutLeft', 'fInR': 'flaperonInRight', 'fOutR': 'flaperonOutRight'}

# ---------- glTF ----------
MATS = ['skin', 'glass', 'gear', 'tyre', 'interior', 'metal', 'cockpit', 'screens', 'chrome']
COLOR = {'glass': [.3, .4, .5, .25], 'gear': [.62, .63, .63, 1], 'tyre': [.015, .015, .017, 1],
         'interior': [.045, .05, .055, 1], 'metal': [.09, .085, .08, 1], 'chrome': [.75, .76, .78, 1], 'flame': [1, .5, .15, .5]}
P90 = [-.5, -.5, -.5, .5]          # working axes -> file: nose +X, up +Y, right +Z
def qmul(a, b):
    ax, ay, az, aw = a; bx, by, bz, bw = b
    return [aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz]

def build(texture_uri, tex_bytes=None, static=False):
    blob = bytearray(); views, accs, meshes, nodes, roots = [], [], [], [], []
    def view(data):
        while len(blob) % 4: blob.append(0)
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(data)}); blob.extend(data); return len(views) - 1
    def acc(a, typ):
        a = np.asarray(a, '<f4')
        d = {'bufferView': view(a.tobytes()), 'componentType': 5126, 'count': len(a), 'type': typ}
        if typ == 'VEC3': d.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        accs.append(d); return len(accs) - 1
    parts = {}
    for i, t in enumerate(tris):
        if (t[1] in ('cockpit', 'screens')) if static else (t[1] == 'interior_mp'): continue
        parts.setdefault(t[0], {}).setdefault(t[1], []).append(i)
    made, later = {}, []
    for part, classes in parts.items():
        if part == 'body': piv, R, q = np.zeros(3), np.eye(3), [0, 0, 0, 1]
        else:
            piv, u, _, letter = H[part]; R, q = align(BASIS[letter], u)
        prims = []
        for cls, ids in classes.items():
            V = np.vstack([(tris[i][2] - piv) @ R for i in ids]); N = np.vstack([tris[i][3] @ R for i in ids])
            pr = {'attributes': {'POSITION': acc(V, 'VEC3'), 'NORMAL': acc(N, 'VEC3')}, 'material': MATS.index('interior' if cls == 'interior_mp' else cls)}
            if cls in ('cockpit', 'screens'): pr['attributes']['TEXCOORD_0'] = acc(np.vstack([cuv[i] for i in ids]), 'VEC2')
            if cls == 'skin': pr['attributes']['TEXCOORD_0'] = acc(np.vstack([uv[i] for i in ids]) / S, 'VEC2')
            prims.append(pr)
        meshes.append({'primitives': prims})
        name = NAME.get(part, part)
        nodes.append({'name': name, 'mesh': len(meshes) - 1}); node = len(nodes) - 1
        made[part] = node
        if part != 'body':
            up_ = PARENT.get(part); base = H[up_][0] if up_ else 0
            nodes.append({'name': name + 'Mount', 'translation': [float(k) for k in piv - base], 'rotation': q, 'children': [node]}); node = len(nodes) - 1
            if up_: later.append((up_, node)); continue
        roots.append(node)
    if not static:
        nodes.append({'name': 'ballRoll'}); made['ballRoll'] = len(nodes) - 1
        nodes.append({'name': 'ballRollMount', 'translation': [float(k) for k in H['ballRoll'][0]], 'rotation': [0, 0, 0, 1], 'children': [made['ballRoll']]}); roots.append(len(nodes) - 1)
    for up_, node in later: nodes[made[up_]].setdefault('children', []).append(node)
    for r in roots:
        n = nodes[r]; t = n.get('translation', [0, 0, 0])
        n['translation'] = [t[1], t[2], t[0]]; n['rotation'] = qmul(P90, n.get('rotation', [0, 0, 0, 1]))
    materials = []
    for c in MATS:
        pbr = {'metallicFactor': .15, 'roughnessFactor': .6}
        if c == 'skin' or c in ('cockpit', 'screens') and static: pbr['baseColorTexture'] = {'index': 0}
        elif c in ('cockpit', 'screens'): pbr['baseColorTexture'] = {'index': 1}; pbr['roughnessFactor'] = .75; pbr['metallicFactor'] = .05
        elif c == 'chrome': pbr.update(baseColorFactor=COLOR[c], metallicFactor=.6, roughnessFactor=.25)
        else: pbr['baseColorFactor'] = COLOR[c]
        m = {'name': c, 'doubleSided': True, 'pbrMetallicRoughness': pbr}
        if c == 'glass': m['alphaMode'] = 'BLEND'
        if c == 'screens' and not static: m['emissiveFactor'] = [.75, .75, .75]; m['emissiveTexture'] = {'index': 1}
        materials.append(m)
    images = [{'uri': texture_uri}, {'uri': 'typhoon_cockpit.png'}] if texture_uri else [{'bufferView': view(tex_bytes), 'mimeType': 'image/jpeg'}]
    while len(blob) % 4: blob.append(0)
    return {'asset': {'version': '2.0', 'copyright': 'GPLv2. Model by Maverick Alex and others (FlightGear); converted and retextured.'},
            'scene': 0, 'scenes': [{'nodes': roots}], 'nodes': nodes, 'meshes': meshes, 'materials': materials,
            'textures': [{'source': k} for k in range(len(images))], 'images': images, 'accessors': accs, 'bufferViews': views,
            'buffers': [{'byteLength': len(blob)}]}, blob

g, blob = build('typhoon_livery.png')
# the afterburner flames and dark nozzles from the previous file are carried over unchanged
UF = '/mnt/user-data/uploads/'; ug = json.load(open(UF + 'typhoon_fg.gltf')); ub = open(UF + 'typhoon_fg.bin', 'rb').read(); mm = {}
def carry(pr):
    m = pr['material']
    if m not in mm: g['materials'].append(copy.deepcopy(ug['materials'][m])); mm[m] = len(g['materials']) - 1
    def one(i):
        a = dict(ug['accessors'][i]); v = dict(ug['bufferViews'][a['bufferView']]); o_ = v.get('byteOffset', 0); d_ = ub[o_:o_ + v['byteLength']]
        while len(blob) % 4: blob.append(0)
        v.update(buffer=0, byteOffset=len(blob)); blob.extend(d_); g['bufferViews'].append(v); a['bufferView'] = len(g['bufferViews']) - 1; g['accessors'].append(a); return len(g['accessors']) - 1
    q = {'attributes': {k: one(i) for k, i in pr['attributes'].items()}, 'material': mm[m]}
    if 'indices' in pr: q['indices'] = one(pr['indices'])
    return q
un = {n['name']: n for n in ug['nodes']}
for pr in ug['meshes'][un['body']['mesh']]['primitives']:
    if 'nozzle' in ug['materials'][pr['material']]['name']: g['meshes'][next(n for n in g['nodes'] if n['name'] == 'body')['mesh']]['primitives'].append(carry(pr))
g['meshes'].append({'primitives': [carry(pr) for pr in ug['meshes'][un['flame']['mesh']]['primitives']]})
g['nodes'].append({'name': 'flame', 'mesh': len(g['meshes']) - 1}); fm = {k: un['flameMount'][k] for k in ('translation', 'rotation')}
g['nodes'].append({'name': 'flameMount', **fm, 'children': [len(g['nodes']) - 1]}); g['scenes'][0]['nodes'].append(len(g['nodes']) - 1)
g['buffers'][0]['byteLength'] = len(blob)
atlas.save(OUT + 'typhoon_cockpit.png', optimize=True)
g['buffers'][0]['uri'] = 'typhoon_fg.bin'
open(OUT + 'typhoon_fg.bin', 'wb').write(blob); json.dump(g, open(OUT + 'typhoon_fg.gltf', 'w'))
for name, size in (('multiplayer.glb', 1024), ('multiplayer-low.glb', 512)):
    j = io.BytesIO(); livery.resize((size, size), Image.LANCZOS).save(j, 'JPEG', quality=90)
    mg, mb = build(None, j.getvalue(), static=True)
    js = json.dumps(mg).encode(); js += b' ' * (-len(js) % 4)
    open(OUT + name, 'wb').write(struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(mb)) + struct.pack('<I4s', len(js), b'JSON') + js
                                 + struct.pack('<I4s', len(mb), b'BIN\0') + bytes(mb))

# ---------- aircraft definition ----------
d = json.load(open('/mnt/user-data/uploads/aircraft_1.json'))
D = d[0] if isinstance(d, list) else d
old = D['parts']
hv = verts('tailHook') - H['tailHook'][0]; r_ = np.hypot(hv[:, 1], hv[:, 2]).max(); tip = hv[np.hypot(hv[:, 1], hv[:, 2]).argmax()]
HOOK = -round(math.degrees(math.asin((H['tailHook'][0][2] + 1.97) / r_) + math.atan2(tip[2], -tip[1])), 1); print('hook angle', HOOK, 'length', r_.round(2))
D['gearTravelTime'], D['airbrakesTravelTime'] = 7, 2
anim = {p['node']: p['animations'] for p in old if 'node' in p}
keep = [p for p in old if 'node' not in p]
byname = {p['name']: p for p in keep}
byname['fuselage']['model'] = 'typhoon_fg.gltf'
def rot(part, fg_degrees, value):
    _, _, sign, letter = H[part]
    return {'type': 'rotate', 'axis': letter, 'value': value, 'ratio': -fg_degrees * sign}
def seq(part, keys, value='gearPosition'):
    # evenly spaced keyframes, like the stock Rafale: 0 = gear down, 1/3, 2/3, 1 = gear up
    _, _, sign, letter = H[part]
    return {'type': 'rotate', 'axis': letter, 'value': value, 'valueRamp': [round(-k * sign, 2) + 0. for k in keys]}
stow = {'type': 'show', 'value': 'gearPosition', 'lt': .99}
gear = {'leftGear': [seq('leftGear', (0, 42.5, 85, 85)), stow], 'rightGear': [seq('rightGear', (0, 42.5, 85, 85)), stow],
        'noseGear': [seq('noseGear', (0, -55, -110, -110)), stow], 'noseDoor': [seq('noseDoor', (90, 90, 90, 0))],
        'door1L': [seq('door1L', (93, 46.5, 0, 0))], 'door1R': [seq('door1R', (93, 46.5, 0, 0))],
        'door2L': [seq('door2L', (79, 79, 79, 0))], 'door2R': [seq('door2R', (79, 79, 79, 0))]}
ja = [jack_angles(k / 3) for k in range(4)]
spin = lambda value, ratio, **k: [{'type': 'rotate', 'axis': 'Z', 'value': value, 'ratio': ratio, **k}]
gear.update({
    'airbrakeJack': [{'type': 'rotate', 'axis': 'X', 'value': 'airbrakesPosition', 'valueRamp': [round(-a[0], 2) + 0. for a in ja]}],
    'airbrakeRod': [{'type': 'rotate', 'axis': 'X', 'value': 'airbrakesPosition', 'valueRamp': [round(-a[1], 2) + 0. for a in ja]}],
    'throttle': [{'type': 'rotate', 'axis': 'X', 'value': 'throttle', 'ratio': 32, 'fmin': 0, 'fmax': 32}],
    'gearGreens': [{'type': 'show', 'value': 'gearPosition', 'lt': .02}], 'hookLight': [{'type': 'show', 'value': 'accessoriesPosition', 'gt': .5}],
    'needleSpeed': spin('kias', -.375, fmin=-300, fmax=0), 'needleAlt100': spin('altitude', -.36), 'needleAlt1000': spin('altitude', -.036),
    'needleAoA': spin('aoa', -6, fmin=-180, fmax=60), 'needleClimb': spin('climbrate', -.025, fmin=-150, fmax=150),
    'needleNL1': spin('rpm', -.027, fmin=-270, fmax=0), 'needleNL2': spin('rpm', -.027, fmin=-270, fmax=0),
    'needleTBT1': spin('rpm', -.0225, fmin=-270, fmax=0), 'needleTBT2': spin('rpm', -.0225, fmin=-270, fmax=0),
    'compassRose': spin('heading360', 1), 'ballRoll': spin('aroll', 1), 'ballPitch': [{'type': 'rotate', 'axis': 'X', 'value': 'atilt', 'ratio': 1}]})
present = {n['name'] for n in g['nodes']}
table = {**anim, **gear,
         'airbrake': [{'type': 'rotate', 'axis': 'X', 'value': 'airbrakesPosition', 'ratio': AB_ANGLE}],
         'flameLeft': anim.get('flameLeft')}
table['flame'] = anim.get('flame')
table['tailHook'] = [{**a_, 'ratio': HOOK} if a_['value'] == 'accessoriesPosition' else a_ for a_ in anim['tailHook']]
for n_, a_ in table.items():                       # flaps: 25 degrees at full, canards 15 degrees leading edge up
    for q_ in a_ or []:
        if q_['value'] == 'flapsPosition' and n_.startswith('flaperon'): q_['ratio'] = -12.5
        if q_['value'] == 'flapsPosition' and n_.startswith('canard'): q_['ratio'] = -7.5
for node, a_ in table.items():
    if node in present and a_:
        keep.append({'name': node + 'Viz', 'type': 'none', 'parent': 'fuselage', 'node': node, 'animations': a_})
for side, P in (('Left', L0), ('Right', R0)):
    byname['gear' + side]['position'] = [round(float(P[0]), 2), -1, -.5]
byname['frontGear']['position'] = [0, round(float(N0[1]), 2), -.5]
byname['frontGearSuspension']['position'] = [0, 0, round(float(N0[2] + .5 + .7), 2)]
byname['tailHook']['position'] = [round(float(k), 2) for k in H['tailHook'][0]]; byname['tailHook']['collisionPoints'] = [[0, round(float(tip[1]), 2), round(float(tip[2]), 2)]]
for a_ in byname['tailHook'].get('animations', []):
    if a_.get('value') == 'accessoriesPosition': a_['ratio'] = HOOK
eye = conv_fg((4.2, 0, 1.33)) + shift
D['cameras']['cockpit']['position'] = [0, round(float(eye[1]), 2), round(float(eye[2]), 2)]
D['parts'] = keep
json.dump(d, open(OUT + 'aircraft.json', 'w'), indent=1)
missing = sorted(set(H) - present - {'flame'} - set(NAME))
print('missing', missing); assert all(p['node'] in present for p in keep if 'node' in p); print('unanimated', sorted(n for n in present if not n.endswith('Mount') and n != 'body' and n not in {p.get('node') for p in keep}))

# ---------- licence and source ----------
shutil.copy('/usr/share/common-licenses/GPL-2', OUT + 'COPYING')
shutil.copy(SRC + 'README', OUT + 'README-FlightGear-1.txt'); shutil.copy(SRC + 'README.2', OUT + 'README-FlightGear-2.txt')
open(OUT + 'convert_from_flightgear.py', 'w').write(open(__file__).read().replace("import math
# ---------- cockpit: original FlightGear panels and buttons, plus new displays, dials and switches ----------
from PIL import ImageFont
INS = SRC + 'Models/Instruments/'
CA = 2048
atlas = Image.new('RGB', (CA, CA), (20, 21, 23)); cd = ImageDraw.Draw(atlas)
def fnt(s, bold=True):
    try: return ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', s)
    except OSError: return ImageFont.load_default()
SHEETS = {'upl1-onoff2.png': (0, 0, 1024), 'ulp1-off2.png': (1024, 0, 1024), 'extrabuttons.png': (0, 1024, 384),
          'mfd-symbols.png': (384, 1024, 128), 'gris-rayas.png': (384, 1152, 128)}
for f, (x, y, s) in SHEETS.items():
    im = np.array(Image.open(INS + f).convert('RGB').resize((s, s), Image.LANCZOS)).astype(int)
    if 'onoff2' in f or 'off2' in f:                    # light grey surround -> the dark grey of the real panel
        m = (np.ptp(im, axis=2) < 22) & (im.min(2) > 118) & (im.max(2) < 205)
        solid_ = np.array(Image.fromarray(m).filter(ImageFilter.MinFilter(5)).filter(ImageFilter.MaxFilter(9))) & m
        im[solid_] = im[solid_] * 0 + [47, 49, 52]
    atlas.paste(Image.fromarray(im.astype('u1')), (x, y))
swatches = {}
def swatch(rgb):
    rgb = tuple(int(c) for c in rgb)
    if rgb not in swatches:
        k = len(swatches); x, y = 384 + 16 * (k % 8), 1280 + 16 * (k // 8); swatches[rgb] = (x, y)
        assert k < 64; cd.rectangle([x, y, x + 15, y + 15], fill=rgb)
    x, y = swatches[rgb]; return np.array([(x + 8) / CA, (y + 8) / CA])
DARK, PANEL, TUB, CASE, KEY, BLACK, OLIVE, YELLOW, WHITE, RED = ((40, 42, 45), (60, 63, 67), (112, 117, 121), (148, 152, 155), (34, 40, 45),
                                                    (14, 14, 15), (86, 90, 52), (226, 178, 30), (225, 228, 228), (170, 34, 30))
GREEN, CYAN = (70, 255, 120), (90, 210, 255)
cuv = {}
def ctri(part, V, N, UV, cls='cockpit'):
    tris.append((part, cls, np.asarray(V, float), np.asarray(N, float))); cuv[len(tris) - 1] = np.asarray(UV, float)
def read_ac_uv(path):
    """like read_ac, but keeps textures and texture coordinates"""
    objs, _ = read_ac(path); out = {}
    ref, kind = None, 0
    recs = []
    for line in open(path, errors='ignore'):
        w = line.split()
        if not w: continue
        if w[0] == 'OBJECT': rec = {'tex': None, 'name': '', 'uv': []}; recs.append(rec)
        elif w[0] == 'name': rec['name'] = line.split('"')[1]
        elif w[0] == 'texture': rec['tex'] = line.split('"')[1]
        elif w[0] == 'SURF': kind = int(w[1], 16) & 15; ref = None
        elif w[0] == 'refs': ref = [int(w[1]), []]
        elif ref and len(w) == 3 and len(ref[1]) < ref[0]:
            ref[1].append((float(w[1]), 1 - float(w[2])))
            if len(ref[1]) == ref[0] and kind == 0: rec['uv'] += [(ref[1][0], ref[1][i], ref[1][i + 1]) for i in range(1, ref[0] - 1)]
    recs = [r for r in recs if r['uv']]
    assert len(recs) == len(objs) and all(r['name'] == o['name'] and len(r['uv']) == len(o['faces']) for r, o in zip(recs, objs))
    for r, o in zip(recs, objs): o['tex'], o['uv'] = r['tex'], np.array(r['uv'])
    return objs
def colour(o, mrgb):
    n, t = o['name'], o['tex']
    if n.startswith('Seat'): return OLIVE if n in ('Seat1',) else DARK
    if n in ('Midm.base', 'Base.Panel.Up', 'MIDS.base', 'MIDS.upper', 'Sup.L', 'Sup.R', 'Caja.R_0') or 'Upper' in n: return DARK
    if n in ('Teclas.L', 'Pant.L'): return KEY
    if n.startswith(('man.', 'stick', 'Gear.stick', 'pedal1', 'CPT')): return (150, 34, 30) if mrgb[0] > .7 and mrgb[1] < .3 else (30, 31, 33)
    if n.startswith('canopyframe') or n in ('fuselage.001_0_1',): return (26, 27, 29)
    if t == 'gris.png' and n.startswith('Cube.0') and o.get('file') == 'mfd2.ac': return CASE
    if t in ('gris02.png',): return (22, 23, 25)
    if t == 'azul.png': return KEY
    if t == 'amarillo.png': return YELLOW
    if t in ('gris-claro.png',): return (92, 96, 100)
    if t in ('gris-1.png', 'gris-2.png', 'gris01.png', 'gris03.png'): return PANEL
    if t == 'rojo.png': return RED
    lum = np.mean(mrgb); return TUB if lum > .4 else PANEL if lum > .2 else (24, 25, 27)
DROP = ('numbers.png', 'pfd-1.png', 'symbols.png')
def part_of(n, f):
    if f == 'stick2.ac': return 'flightStick'
    if n.startswith('man.') and '001' not in n: return 'throttle'
    if n.startswith('Gear.status.on'): return 'gearGreens'
    if n == 'Hook.on': return 'hookLight'
    if n.startswith('canopyframe'): return 'canopy'
    return 'body'
placed = {}
def add_cockpit(path, offset=(0, 0, 0), only=None):
    f = os.path.basename(path); _, mats = read_ac(path)
    for o in read_ac_uv(path):
        n = o['name']; o['file'] = f
        if only and not only(o): continue
        if o['tex'] in DROP or (n.endswith('.on') and n != 'Hook.on') or '.on.' in n and not n.startswith('Gear.status.on'): continue
        part = part_of(n, f)
        lift = np.array([0, -.0006, .0003]) if part in ('gearGreens', 'hookLight') else 0
        P = conv_ac(o['P']) + conv_fg(offset) + shift + lift
        F = np.array([q[:3] for q in o['faces']]); start = len(tris)
        fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1)[:, None] + 1e-12
        around = [[] for _ in P]
        for i, q in enumerate(F):
            for v in q: around[v].append(i)
        for i, q in enumerate(F):
            nr = []
            for v in q:
                near = fn[around[v]]; s = near[near @ fn[i] > .75].sum(0); nr.append(s / (np.linalg.norm(s) + 1e-12))
            if o['tex'] in SHEETS:
                x, y, s = SHEETS[o['tex']]; t = (np.array([x, y]) + np.clip(o['uv'][i], 0, 1) * s) / CA
            elif n.startswith('Eject'):
                t = np.tile(swatch(YELLOW if int((math.atan2(P[q].mean(0)[0], P[q].mean(0)[2] - .54) + 7) / .33) % 2 else BLACK), (3, 1))
            else: t = np.tile(swatch(colour(o, mats[o['faces'][i][3]])), (3, 1))
            ctri(part, P[q], nr, t)
        placed.setdefault(n, []).append((start, len(tris)))

add_cockpit(SRC + 'Models/typhoon.ac', only=lambda o: classify(o)[1] == 'interior' or o['name'] == 'canopyframe')
for f, off in (('cockpit.ac', (0, 0, 0)), ('mfd2.ac', (0, 0, 0)), ('power.ac', (0, 0, 0)), ('stick2.ac', (3.72, 0, .57)),
               ('pedals.ac', (3.4742, 0, .5)), ('mids-panel.ac', (0, 0, 0))): add_cockpit(INS + f, off)

# --- small modelling helpers
def solid(part, V, faces, rgb, cls='cockpit'):
    V = np.asarray(V, float); c = V.mean(0)
    for q in faces:
        for a, b, d in [(q[0], q[k], q[k + 1]) for k in range(1, len(q) - 1)]:
            n = np.cross(V[b] - V[a], V[d] - V[a]); ln = np.linalg.norm(n)
            if ln < 1e-12: continue
            n /= ln; t = [a, b, d]
            if n @ (V[t].mean(0) - c) < 0: n = -n; t = [a, d, b]
            ctri(part, V[t], [n] * 3, np.tile(swatch(rgb), (3, 1)), cls)
def frame(n):
    n = n / np.linalg.norm(n); a = np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [0, 1., 0]); a /= np.linalg.norm(a); return a, np.cross(n, a), n
def tube(part, p, q, r, rgb, r2=None, k=10, cls='cockpit'):
    p, q = np.asarray(p, float), np.asarray(q, float); a, b, _ = frame(q - p); r2 = r if r2 is None else r2
    an = np.arange(k) * 2 * np.pi / k; ring = np.cos(an)[:, None] * a + np.sin(an)[:, None] * b
    V = np.vstack([p + ring * r, q + ring * r2])
    solid(part, V, [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)] + [list(range(k)), list(range(k, 2 * k))], rgb, cls)
def picture(part, corners, box, cls='screens', grid=1):
    """textured quad; corners: top-left, top-right, bottom-right, bottom-left as the pilot sees it"""
    c = np.asarray(corners, float); x, y, w, h = box
    uvq = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]]) / CA
    n = np.cross(c[3] - c[0], c[1] - c[0]); n /= np.linalg.norm(n)
    for t in ((0, 1, 2), (0, 2, 3)): ctri(part, c[list(t)], [n] * 3, uvq[list(t)], cls)
cock = [i for i in cuv]
CV = np.array([tris[i][2] for i in cock if tris[i][0] == 'body'])
def ray(o, d):
    o, d = np.asarray(o, float), np.asarray(d, float); e1, e2 = CV[:, 1] - CV[:, 0], CV[:, 2] - CV[:, 0]
    h = np.cross(d, e2); a = (e1 * h).sum(1); ok = np.abs(a) > 1e-12; f = np.where(ok, 1 / np.where(ok, a, 1), 0); s = o - CV[:, 0]
    u = f * (s * h).sum(1); q = np.cross(s, e1); v = f * (q @ d); t = f * (e2 * q).sum(1)
    m = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-4)
    return o + d * t[m].min() if m.any() else None

# --- the three main displays: find each screen in the original bezel, then draw on it
def dial(cx, cy, r, title, marks, a0, a1, unit='', col=CYAN):
    cd.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=3)
    for k, m in enumerate(marks):
        a = math.radians(a0 + (a1 - a0) * k / (len(marks) - 1)); s, c = math.sin(a), -math.cos(a)
        cd.line([cx + s * r * .86, cy + c * r * .86, cx + s * r, cy + c * r], fill=WHITE, width=3)
        if m != '': cd.text((cx + s * r * .68, cy + c * r * .68), str(m), fill=WHITE, font=fnt(max(11, int(r * .17))), anchor='mm')
    cd.text((cx, cy + r * .38), title, fill=GREEN, font=fnt(int(r * .2)), anchor='mm')
    if unit: cd.text((cx, cy + r * .58), unit, fill=(150, 160, 165), font=fnt(int(r * .14)), anchor='mm')
import math
SCR = {'L': (512, 1024), 'C': (960, 1024), 'R': (1408, 1024)}; Q = 448
for x, y in SCR.values(): cd.rectangle([x, y, x + Q - 1, y + Q - 1], fill=(5, 7, 10))
DIALS = []   # screen, centre fraction, radius fraction, node, length, colour
def gauge(scr, fx, fy, fr, node, *a, colour=WHITE, length=.8, **k):
    x, y = SCR[scr]; dial(x + fx * Q, y + fy * Q, fr * Q, *a, **k)
    for nd, ln in (node if isinstance(node, list) else [(node, length)]): DIALS.append((scr, fx, fy, fr * ln, nd, colour))
gauge('L', .27, .28, .21, 'needleSpeed', 'KIAS', [0, 100, 200, 300, 400, 500, 600, 700, 800], 0, 300, 'KT')
gauge('L', .73, .28, .21, [('needleAlt100', .85), ('needleAlt1000', .55)], 'ALT', list(range(10)) + [''], 0, 360, 'x100 FT')
gauge('L', .27, .75, .21, 'needleAoA', 'AoA', [-10, 0, 10, 20, 30], -60, 180, 'DEG', col=(255, 176, 0), colour=(255, 200, 60))
gauge('L', .73, .75, .21, 'needleClimb', 'V/S', [-6, -4, -2, 0, 2, 4, 6], -240, 60, 'x1000 FPM')
gauge('R', .27, .33, .2, 'needleNL1', 'NL', [0, 20, 40, 60, 80, 100], 0, 270, 'LEFT %')
gauge('R', .73, .33, .2, 'needleNL2', 'NL', [0, 20, 40, 60, 80, 100], 0, 270, 'RIGHT %')
gauge('R', .27, .78, .18, 'needleTBT1', 'TBT', [0, 2, 4, 6, 8, 10], 0, 270, 'LEFT')
gauge('R', .73, .78, .18, 'needleTBT2', 'TBT', [0, 2, 4, 6, 8, 10], 0, 270, 'RIGHT')
x, y = SCR['R']; cd.text((x + Q / 2, y + 24), 'ENGINES', fill=GREEN, font=fnt(22), anchor='mm')
x, y = SCR['C']; cx, cy = x + Q // 2, y + Q // 2 + 14
for r in (70, 118): cd.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(40, 70, 90), width=2)
cd.text((x + 14, y + 12), 'HSI', fill=GREEN, font=fnt(22)); cd.text((x + Q - 14, y + 12), 'HDG UP', fill=(150, 160, 165), font=fnt(16), anchor='ra')
rose = (512, 1472, 320); rx, ry, rs = rose; rc = rs / 2
cd.rectangle([rx, ry, rx + rs, ry + rs], fill=(5, 7, 10)); cd.ellipse([rx + 3, ry + 3, rx + rs - 3, ry + rs - 3], outline=CYAN, width=3)
for h in range(0, 360, 5):
    a = math.radians(h); s, c = math.sin(a), -math.cos(a); l = 18 if h % 30 == 0 else 13 if h % 10 == 0 else 7
    cd.line([rx + rc + s * (rc - 4), ry + rc + c * (rc - 4), rx + rc + s * (rc - 4 - l), ry + rc + c * (rc - 4 - l)], fill=WHITE, width=3 if l > 10 else 2)
    if h % 30 == 0:
        im = Image.new('L', (44, 30)); ImageDraw.Draw(im).text((22, 15), {0: 'N', 90: 'E', 180: 'S', 270: 'W'}.get(h, str(h // 10)), fill=255, font=fnt(22), anchor='mm')
        im = im.rotate(-h, expand=True, resample=Image.BICUBIC); px, py = rx + rc + s * (rc - 38), ry + rc + c * (rc - 38)
        atlas.paste((255, 214, 90) if h % 90 == 0 else WHITE, (int(px - im.width / 2), int(py - im.height / 2)), im)
def screen_quad(name):
    best = None
    for a, b in placed[name]:
        idx = range(a, b); areas = {}
        V = np.array([tris[i][2] for i in idx]); ar = np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1); big = V[ar > ar.max() * .6].reshape(-1, 3)
    lo, hi = big.min(0), big.max(0)
    fit = np.linalg.lstsq(np.c_[big[:, [0, 2]], np.ones(len(big))], big[:, 1], rcond=None)[0]
    pt = lambda px, pz: np.array([px, fit @ [px, pz, 1], pz])
    c = [pt(lo[0], hi[2]), pt(hi[0], hi[2]), pt(hi[0], lo[2]), pt(lo[0], lo[2])]
    n = np.cross(c[3] - c[0], c[1] - c[0]); n /= np.linalg.norm(n); n = n if n[1] < 0 else -n
    return np.array(c), n
SQ = {}
H_EXTRA = {}
NEEDLES = []
def on_screen(s, fx, fy, off):
    c, n = SQ[s]; return c[0] + (c[1] - c[0]) * fx + (c[3] - c[0]) * fy + n * off
for s, name in (('L', 'Circle.006'), ('C', 'Circle.005'), ('R', 'Circle.002')):
    c, n = screen_quad(name); w, h = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0]); m = c.mean(0); k = min(w, h) * .97
    ex, ey = (c[1] - c[0]) / w, (c[3] - c[0]) / h
    c = np.array([m - ex * k / 2 - ey * k / 2, m + ex * k / 2 - ey * k / 2, m + ex * k / 2 + ey * k / 2, m - ex * k / 2 + ey * k / 2])
    SQ[s] = (c, n); picture('body', c + n * .0012, (*SCR[s], Q, Q))
    print('screen', s, c.mean(0).round(3), 'size', round(k, 3), 'normal', n.round(2))
def flat_part(node, s, fx, fy, shape, box=None, rgb=None, off=.002):
    """a part that spins in the plane of a display"""
    c, n = SQ[s]; size = np.linalg.norm(c[1] - c[0]); ex, up = (c[1] - c[0]) / size, (c[0] - c[3]) / np.linalg.norm(c[0] - c[3]); o = on_screen(s, fx, fy, off)
    H_EXTRA[node] = (o, -n, 1, 'Z')
    if box:
        r = shape * size; picture(node, [o - ex * r + up * r, o + ex * r + up * r, o + ex * r - up * r, o - ex * r - up * r], box)
    else:
        P = [o + (ex * a + up * b) * size for a, b in shape]
        for k in range(1, len(P) - 1): ctri(node, [P[0], P[k], P[k + 1]], [n] * 3, np.tile(swatch(rgb), (3, 1)), 'screens')
for k, (s, fx, fy, ln, node, col) in enumerate(DIALS):
    flat_part(node, s, fx, fy, [(-.011, -.02), (.011, -.02), (.003, ln), (-.003, ln)], rgb=col, off=.0022 + .0004 * ('1000' in node))
flat_part('compassRose', 'C', .5, .53, .36, box=(rx, ry, rs, rs), off=.0018)
c_, n_ = SQ['C']; size = np.linalg.norm(c_[1] - c_[0]); ex, up = (c_[1] - c_[0]) / size, (c_[0] - c_[3]) / np.linalg.norm(c_[0] - c_[3]); o = on_screen('C', .5, .53, .0026)
for sh, col in (([(-.004, -.05), (.004, -.05), (.004, .05), (-.004, .05)], (255, 214, 90)), ([(-.045, .004), (.045, .004), (.045, .013), (-.045, .013)], (255, 214, 90)),
                ([(-.018, .40), (.018, .40), (0, .365)], (255, 214, 90))):
    P = [o + (ex * a + up * b) * size for a, b in sh]
    for k in range(1, len(P) - 1): ctri('body', [P[0], P[k], P[k + 1]], [n_] * 3, np.tile(swatch(col), (3, 1)), 'screens')

# --- standby attitude ball, top right, in the place of the original little dial
bx, by, bw, bh = 832, 1472, 320, 160
cd.rectangle([bx, by, bx + bw, by + bh // 2], fill=(59, 120, 201)); cd.rectangle([bx, by + bh // 2, bx + bw, by + bh], fill=(122, 78, 42))
cd.line([bx, by + bh // 2, bx + bw, by + bh // 2], fill=WHITE, width=3)
for p in range(-60, 61, 10):
    if p: yy = by + bh / 2 - p / 90 * bh / 2; w = 14 if p % 30 == 0 else 8; cd.line([bx + bw / 2 - w, yy, bx + bw / 2 + w, yy], fill=WHITE, width=2)
hit = ray([.13, 4.4, 1.107], [0, 1, 0]); fc = np.array([.13, 5.112, 1.107]); print('standby face', fc.round(3))
solid('body', [fc + [a, d, b] for d in (0, .004) for a, b in ((-.034, -.034), (.034, -.034), (.034, .034), (-.034, .034))], [[0, 1, 2, 3], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], (30, 32, 34))
rb = .026; bc = fc + [0, .010, 0]
for i in range(12):
    for j in range(24):
        g_ = []
        for a, b in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
            la, lo_ = math.pi / 2 - a * math.pi / 12, (b / 24 - .5) * 2 * math.pi
            d = np.array([math.cos(la) * math.sin(lo_), -math.cos(la) * math.cos(lo_), math.sin(la)]); g_.append((bc + d * rb, d, ((bx + 1 + (b / 24) * (bw - 2)) / CA, (by + 1 + a / 12 * (bh - 2)) / CA)))
        for t in ((0, 1, 2), (0, 2, 3)): ctri('ballPitch', [g_[k][0] for k in t], [g_[k][1] for k in t], [g_[k][2] for k in t], 'screens')
H_EXTRA['ballRoll'] = (bc, np.array([0, 1., 0]), 1, 'Z'); H_EXTRA['ballPitch'] = (bc, np.array([1., 0, 0]), 1, 'X')
for k in range(24):      # bezel ring
    a, b = 2 * math.pi * k / 24, 2 * math.pi * (k + 1) / 24; q = lambda t, r, d: fc + [math.sin(t) * r, d, math.cos(t) * r]
    solid('body', [q(a, .0235, -.016), q(b, .0235, -.016), q(b, .031, -.016), q(a, .031, -.016), q(a, .0235, 0), q(b, .0235, 0), q(b, .031, 0), q(a, .031, 0)],
          [[0, 1, 2, 3], [0, 1, 5, 4], [2, 3, 7, 6]], BLACK)
solid('body', [fc + [-.014, -.018, -.001], fc + [.014, -.018, -.001], fc + [.014, -.018, .001], fc + [-.014, -.018, .001], fc + [0, -.0175, 0]], [[0, 1, 2, 3]], (255, 214, 90), 'screens')

# --- text screens: warning panel, head-up panel readout, keypad readout
def remap(name, box, cls='screens'):
    for a, b in placed.get(name, []):
        V = np.array([tris[i][2] for i in range(a, b)]); lo, hi = V.reshape(-1, 3).min(0), V.reshape(-1, 3).max(0)
        for i in range(a, b):
            p = tris[i][2]; u = (p[:, 0] - lo[0]) / (hi[0] - lo[0]); v = 1 - (p[:, 2] - lo[2]) / (hi[2] - lo[2])
            cuv[i] = np.c_[(box[0] + u * box[2]) / CA, (box[1] + v * box[3]) / CA]; tris[i] = (tris[i][0], cls, *tris[i][2:])
def text_screen(box, lines, size):
    x, y, w, h = box; cd.rectangle([x, y, x + w - 1, y + h - 1], fill=(6, 9, 8))
    for k, (t, c) in enumerate(lines): cd.text((x + 8, y + 6 + k * size * 1.35), t, fill=c, font=fnt(size))
AMB = (255, 176, 0)
text_screen((832, 1632, 320, 150), [('', GREEN), ('   STBY  COMMS 1', GREEN), ('   FUEL FWD REAR', GREEN), ('   RAD 1   RAD 2', AMB)], 21); remap('midsscreen', (832, 1632, 320, 150))
text_screen((832, 1782, 160, 160), [('DWP', WHITE), ('SYS OK', GREEN), ('HYD OK', GREEN), ('FUEL OK', GREEN)], 22); remap('Cube.007', (832, 1782, 160, 160)); remap('Cube.008_1', (832, 1782, 160, 160))
text_screen((992, 1782, 160, 100), [('MDE', AMB), ('READY', GREEN)], 28); remap('Pant.L', (992, 1782, 160, 100))

# --- side consoles and centre pedestal: labelled panels with real knobs, switches and buttons
def console(box, corners, rows, title):
    """corners as picture(); rows: list of (label, kind) lists; kinds: knob, switch, button, guard"""
    x, y, w, h = box; cd.rectangle([x, y, x + w - 1, y + h - 1], fill=(98, 103, 107)); c = np.asarray(corners, float)
    n = np.cross(c[3] - c[0], c[1] - c[0]); n /= np.linalg.norm(n); size = np.linalg.norm(c[1] - c[0])
    cd.text((x + w / 2, y + 12), title, fill=WHITE, font=fnt(16), anchor='mm'); H_ = (h - 26) / len(rows)
    for r, row in enumerate(rows):
        yy = y + 26 + r * H_; cd.rectangle([x + 5, yy + 2, x + w - 6, yy + H_ - 3], outline=(58, 62, 66), width=2)
        for k, (lab, kind) in enumerate(row):
            px, py = x + w * (k + .5) / len(row), yy + H_ * .58
            cd.text((px, yy + H_ * .2), lab, fill=WHITE, font=fnt(11), anchor='mm')
            if kind == 'guard':
                for s_ in range(-3, 4): cd.polygon([(px + s_ * 8 - 4, py + 13), (px + s_ * 8, py + 13), (px + s_ * 8 + 8, py - 13), (px + s_ * 8 + 4, py - 13)], fill=YELLOW)
            p = c[0] + (c[1] - c[0]) * (px - x) / w + (c[3] - c[0]) * (py - y) / h; e = (c[1] - c[0]) / size; f = (c[0] - c[3]) / np.linalg.norm(c[0] - c[3])
            if kind == 'knob':
                tube('body', p, p + n * .010, .0075, (34, 35, 37), .0065, 12); tip = p + n * .0102
                solid('body', [tip - e * .001, tip + e * .001, tip + e * .001 + f * .006, tip - e * .001 + f * .006, tip + n * .0004], [[0, 1, 2, 3]], WHITE)
            elif kind in ('switch', 'guard'):
                tube('body', p, p + n * .002, .0045, CASE, k=8); tube('body', p, p + n * .013 + f * .004, .0014, (200, 203, 205), .0024, 8)
            else:
                b_ = [p + e * a * .007 + f * b * .007 + n * d for d in (0, .004) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                solid('body', b_, [[4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], (24, 30, 34))
                t4 = [p + e * a * .0055 + f * b * .0055 + n * .0044 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; solid('body', t4 + [p], [[0, 1, 2, 3]], (60, 200, 150), 'screens')
    picture('body', c + n * .0008, box, 'cockpit')
def top_z(x, y): return ray([x, y, .735], [0, 0, -1])
K, SW, BT, GD = 'knob', 'switch', 'button', 'guard'
def lay(x0, x1, y0, y1):
    q = [top_z(a, b) for a, b in ((x0, y1), (x1, y1), (x1, y0), (x0, y0))]
    if any(p is None for p in q): print('no surface', x0, y0); return None
    g_ = [top_z(a, b) for a in np.linspace(x0, x1, 9) for b in np.linspace(y0, y1, 13)]; z = max(p[2] for p in g_ if p is not None) + .0008; q = [np.array([p[0], p[1], z]) for p in q]; print('console', [p.round(3).tolist() for p in q]); return q
left_, right_ = lay(-.455, -.335, 4.43, 4.62), lay(.335, .455, 4.40, 4.72)
right2 = lay(.335, .455, 4.73, 4.90)
if left_: console((0, 1420, 250, 400), left_, [[('TRIM', K), ('RUDDER', K), ('PITCH', K)], [('COMMS', K), ('TACAN', K), ('INTER', K)], [('LP COCK', GD), ('ENG', SW), ('CANOPY', GD)], [('ANTI-G', SW), ('OXY', SW), ('TEST', SW)]], 'FLIGHT CONTROL / COMMS')
if right_: console((250, 1420, 250, 620), right_, [[('APU', SW), ('BATT', SW), ('GEN L', SW), ('GEN R', SW)], [('HYD L', SW), ('HYD R', SW), ('PUMP', SW), ('PROBE', GD)], [('FUEL', K), ('XFER', K), ('DUMP', GD)], [('CABIN', K), ('TEMP', K), ('FLOW', K)], [('PANEL', K), ('FLOOD', K), ('STROBE', SW)], [('NAV', SW), ('TAXI', SW), ('FORM', SW), ('IFF', SW)]], 'SYSTEMS')
if right2: console((1152, 1740, 250, 300), right2, [[('ECS', K), ('DEMIST', K), ('SUIT', K)], [('GPWS', SW), ('LINS', SW), ('ECM', SW)], [('CIPHER', K), ('MODE', K), ('VOL', K)]], 'ENVIRONMENT')
eye0 = conv_fg((4.2, 0, 1.33)) + shift
ped = [ray([a, 4.6, b], [0, 1, 0]) for a, b in ((-.055, .80), (.055, .80), (.055, .715), (-.055, .715))]
print('pedestal', [None if p is None else p.round(3).tolist() for p in ped])
if all(p is not None for p in ped):
    console((1152, 1472, 256, 256), ped, [[('GND', BT), ('T/O', BT), ('NAV', BT)], [('A/A', BT), ('LDG', BT), ('RCVR', GD)], [('L-C', BT), ('DISP', K), ('C-R', BT)]], 'PHASE / DISPLAYS')
# --- head-up display frame around the original glass
for s in (-1, 1):
    tube('body', [s * .098, 5.02, 1.165], [s * .124, 5.075, 1.24], .005, DARK); tube('body', [s * .124, 5.075, 1.24], [s * .118, 5.11, 1.335], .004, DARK, .003)
arc = [np.array([math.sin(a) * .118, 5.11 + .015 * math.cos(a), 1.335 + .062 * math.cos(a)]) for a in np.linspace(-math.pi / 2, math.pi / 2, 13)]
for a, b in zip(arc, arc[1:]): tube('body', a, b, .003, DARK, k=6)
# --- throttle and stick pivots
H_EXTRA['throttle'] = (np.vstack([tris[i][2] for i in cuv if tris[i][0] == 'throttle']).mean(0) - [0, 0, .13], np.array([1., 0, 0]), 1, 'X')
H_EXTRA['gearGreens'] = H_EXTRA['hookLight'] = (np.zeros(3), np.array([1., 0, 0]), 1, 'X')
", open('/home/claude/cockpit_part.py').read()))
open(OUT + 'CREDITS.md', 'w').write('''Eurofighter Typhoon for GeoFS, converted from the FlightGear aircraft.

Original work (GPLv2): model by Maverick Alex; FDM by Detlef Faber; textures and carrier work by AlMurSi;
lights, displays and autopilot by Algernon. See the README-FlightGear files.

Changes (December 2026): converted to glTF, rescaled and reoriented, moving parts re-rigged for GeoFS,
new UV layout and painted texture, gear bays opened, gear and door sequence, airbrake jack,
refuelling probe panel closed, cockpit rebuilt from the FlightGear panels with new displays, new multiplayer models. These changes are also released under GPLv2 (see COPYING).
''')
with zipfile.ZipFile('/mnt/user-data/outputs/typhoon_flightgear_geofs.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in sorted(os.listdir(OUT)): z.write(OUT + f, f)
