"""Bake the Doctor Doom model into index.html as a dots-only point cloud.

Build-time only: Python with numpy, scipy, Pillow.
    python bake.py          sample the model (a few minutes), then write index.html
    python bake.py --page   only rewrite index.html from template.html and the cached dots
Every dot is a blue-noise sample of the model in its standing pose and carries the texture colour,
ambient occlusion and key-light shadow at that spot. Triangles are stored only to hide dots on the
far side: they never colour a pixel.
"""
import base64, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from model import Model, unit

HERE = Path(__file__).resolve().parent; CACHE = HERE / '.bake-cache'
MODEL = HERE / 'victor_von_doom.glb'  # download from Sketchfab, see README
SPACING = .0095                      # standard dot spacing, in scene units
UNIT = .0125                         # spacing is stored as a byte fraction of this
LEVELS, RATIO = 12, 1.15             # coarse-to-fine levels used by the page's dot LOD
FLOOR = -6.9                         # below the feet: the whole figure is kept
WAIST = .42                          # below this the dots are a little coarser, to keep the file light
LIGHT = np.array([-.436, .698, .568]); LIGHT = LIGHT / np.linalg.norm(LIGHT)
# What a dot is made of, and which cue of the sequence it belongs to.
STEEL, CLOTH, EYE, SKIN = range(4)
EYES, MASK, TORSO, CAPE, CHAIN, CLASP, HOOD, ARMOUR = range(8)


def islands(m):
    """Connected-component label per vertex."""
    _, weld = np.unique(np.round(m['v'], 4), axis=0, return_inverse=True); weld = weld.ravel(); f = weld[m['f']]; n = weld.max() + 1
    edges = coo_matrix((np.ones(2*len(f)), (np.r_[f[:, 0], f[:, 1]], np.r_[f[:, 1], f[:, 2]])), (n, n))
    return connected_components(edges, directed=False)[1][weld]


def doom_parts():
    model = Model(MODEL); parts = []
    def add(mi, pick, detail, group, scope):
        m = model.mesh(mi); m['v'] = (m['v'] - [-.05, 3.22, 0.]) * 2
        if pick: m['f'] = m['f'][pick(m, islands(m))[m['f'][:, 0]]]
        parts.append(dict(m, mi=mi, space=SPACING*detail, group=group, scope=scope))
    def boxes(test):                  # choose islands by the size and place of their bounds
        return lambda m, l: np.array([test(m['v'][l == c].min(0), m['v'][l == c].max(0)) for c in range(l.max() + 1)])[l]
    link = lambda lo, hi: .05 < hi[0]-lo[0] < .22 and 1.9 < lo[1] < 2.5 and lo[2] > .6
    head = lambda lo, hi: lo[1] > 2.5
    disc = lambda lo, hi: lo[2] > .5
    no = lambda test: lambda lo, hi: not test(lo, hi)
    # Culled against the whole figure: only the mask itself is kept, never the helmet under the hood.
    add(2, None, .2, EYES, 'all'); add(3, None, .2, EYES, 'all')
    add(5, None, .36, MASK, 'all'); add(10, None, .36, MASK, 'all'); add(4, boxes(head), .36, MASK, 'all')
    skin = parts[-1]; skin['f'] = skin['f'][skin['v'][skin['f']][:, :, 1].max(1) > 3.34]; skin['above'] = 3.34   # face shows only through the eye openings
    add(4, boxes(no(head)), 1, TORSO, 'body'); add(9, boxes(no(link)), 1, ARMOUR, 'body'); add(8, boxes(no(disc)), 1, ARMOUR, 'body')
    add(9, boxes(link), .5, CHAIN, 'chain'); add(8, boxes(disc), .6, CLASP, 'clasp')
    add(7, None, 1.12, CAPE, 'cape'); add(6, None, .8, HOOD, 'hood')
    return model, parts


def bake():
    rng = np.random.default_rng(0xD00F2026)
    model, parts = doom_parts()
    for m in parts:
        m['f'] = m['f'][m['v'][m['f']][:, :, 1].max(1) >= FLOOR]; tri = m['v'][m['f']]
        m['area'] = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1) / 2
    parts = [m for m in parts if m['area'].sum() > 1e-5]
    mix = lambda values, f, w: (values[f] * w[:, :, None]).sum(1)
    def scatter(m, count):
        ids = rng.choice(len(m['f']), count, p=m['area'] / m['area'].sum())
        a = np.sqrt(rng.random((count, 1))); b = rng.random((count, 1)); return m['f'][ids], np.concatenate([1-a, a*(1-b), a*b], 1)
    for m in parts: m['cloud'] = mix(m['v'], *scatter(m, int(m['area'].sum() * 45000) + 1)).astype(np.float32)
    clouds = {scope: np.concatenate([m['cloud'] for m in parts if scope == 'all' or m['scope'] == scope]) for scope in {'all'} | {m['scope'] for m in parts}}
    print('occlusion cloud', len(clouds['all']), flush=True)

    maps = {}
    def unobstructed(p, d, cell, slack, scope='all'):
        """Is p the surface nearest to a distant viewer in direction d?"""
        side = unit(np.cross([[0, 1, 0]], d[None]) if abs(d[1]) < .95 else np.cross([[1, 0, 0]], d[None]))[0]
        up = np.cross(d, side); size = int(16 / cell)
        index = lambda q: np.clip(((q @ up + 8)/cell).astype(int), 0, size-1)*size + np.clip(((q @ side + 8)/cell).astype(int), 0, size-1)
        key = (d.tobytes(), cell, scope)
        if key not in maps:
            solid = clouds[scope]; maps[key] = np.full(size * size, -np.inf, np.float32)
            np.maximum.at(maps[key], index(solid), (solid @ d).astype(np.float32))
        return p @ d >= maps[key][index(p)] - slack

    def poisson(p, radius, rounds=40):
        """Maximal blue-noise subset by parallel dart throwing."""
        pairs = cKDTree(p).query_pairs(radius, output_type='ndarray'); rank = rng.permutation(len(p))
        state = np.zeros(len(p), np.int8)     # 0 undecided, 1 kept, 2 removed
        for _ in range(rounds):
            pairs = pairs[(state[pairs[:, 0]] == 0) & (state[pairs[:, 1]] == 0)]; win = state == 0
            low = np.where(rank[pairs[:, 0]] < rank[pairs[:, 1]], pairs[:, 1], pairs[:, 0]); win[low] = False
            state[win] = 1
            for a, b in ((0, 1), (1, 0)): state[pairs[win[pairs[:, a]], b]] = 2
            if not (state == 0).any(): break
        return state == 1

    orbit = [np.array([np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e)]) for e, n in ((.045, 36), (.18, 12), (-.07, 18)) for a in np.linspace(0, 2*np.pi, n, endpoint=False)]
    def visible(p, scope):
        look = (.012, .014) if scope == 'all' else (.02, .04)   # these are built from closely stacked layers
        seen = np.zeros(len(p), bool)
        for d in orbit:
            todo = np.flatnonzero(~seen); seen[todo] = unobstructed(p[todo], d, look[0], look[1], scope)
        return seen
    k = np.arange(64) + .5; polar = np.arccos(1 - 2*k/64); azimuth = np.pi*(1 + 5**.5)*k
    dome = np.stack([np.cos(azimuth)*np.sin(polar), np.cos(polar), np.sin(azimuth)*np.sin(polar)], 1)
    jitter = rng.normal(0, .035, (10, 3)); out = []
    for m in parts:
        mi, space = m['mi'], m['space']; total = m['area'].sum()
        f, w = scatter(m, int(total / space**2 * 5) + 50); pos = mix(m['v'], f, w)
        _, first = np.unique(np.floor(pos / (space*.8)).astype(int), axis=0, return_index=True)
        keep = first[pos[first, 1] >= m.get('above', FLOOR)]; f, w, pos = f[keep], w[keep], pos[keep]
        keep = visible(pos, m['scope']); f, w, pos = f[keep], w[keep], pos[keep]
        if len(pos) < 8: continue
        keep = poisson(pos, space); f, w, pos = f[keep], w[keep], pos[keep]
        low = np.flatnonzero(pos[:, 1] < WAIST)
        if len(low) > 8:
            drop = np.ones(len(pos), bool); drop[low[poisson(pos[low], space * 1.35)]] = False; drop[pos[:, 1] >= WAIST] = False
            f, w, pos = f[~drop], w[~drop], pos[~drop]
        level = np.full(len(pos), float(LEVELS))
        for l in range(LEVELS - 1, -1, -1):
            c = np.flatnonzero(level == l + 1); level[c[poisson(pos[c], space * RATIO**(LEVELS - l))]] = l

        uv = mix(m['uv'], f, w); t3 = m['uv'][m['f']]; e1 = t3[:, 1]-t3[:, 0]; e2 = t3[:, 2]-t3[:, 0]
        uvarea = np.abs(e1[:, 0]*e2[:, 1] - e1[:, 1]*e2[:, 0]).sum() / 2
        size = int(np.clip(2**np.round(np.log2(np.sqrt(total / max(uvarea, 1e-9)) / space * 1.2)), 256, 4096))
        face = m['group'] <= MASK
        if face: size = 1024             # the mask's full texture: seams, rivets and worn edges
        mat = m['mat']; tex = lambda ref: model_sample(model.image(ref['index'], size), uv)
        rgb = tex(mat['pbrMetallicRoughness']['baseColorTexture'])
        cavity = tex(mat['occlusionTexture'])[:, 0] if 'occlusionTexture' in mat else np.ones(len(pos))
        if face:
            if 'occlusionTexture' in mat: cavity = 1 - mat['occlusionTexture'].get('strength', 1)*(1 - cavity)
            soft = np.asarray(Image.fromarray((model.image(mat['pbrMetallicRoughness']['baseColorTexture']['index'], size)*255).astype('u1')).filter(ImageFilter.GaussianBlur(7)), np.float32)/255
            rgb = np.clip(rgb + .9*(rgb - model_sample(soft, uv)), 0, 1)     # local contrast keeps engraving legible as dots
        n = geo = unit(mix(m['n'], f, w))
        if 'normalTexture' in mat and m['t'] is not None:
            t = mix(m['t'], f, w); t = unit(t - geo*(geo*t).sum(1, keepdims=True)); bump = tex(mat['normalTexture'])*2 - 1
            n = unit(t*bump[:, :1]*1.25 + np.cross(geo, t)*np.sign(mix(m['s'], f, w))*bump[:, 1:2]*1.25 + geo*np.maximum(.1, bump[:, 2:3]))

        lifted = pos + geo*.03; ao = np.zeros(len(pos)); weight = np.zeros(len(pos))
        for d in dome:
            c = np.maximum(0, geo @ d); c = np.where(c > .08, c, 0); weight += c; ao += c*unobstructed(lifted, d, .03, .05)
        ao = ao / np.maximum(1e-6, weight); shade = np.zeros(len(pos))
        for j in jitter: shade += unobstructed(lifted, unit((LIGHT + j)[None])[0], .022, .04)/10

        group = np.full(len(pos), m['group']); lum = rgb @ np.array([.2126, .7152, .0722])
        green = (rgb[:, 1] > rgb[:, 0]*1.08) & (rgb[:, 1] > rgb[:, 2]*1.02) & (rgb.max(1) - rgb.min(1) > .03)
        kind = np.where(green, CLOTH, STEEL)
        if mi in (6, 7): kind[:] = CLOTH
        if mi in (2, 3): kind[:] = EYE
        if mi == 10: kind[:] = STEEL
        if mi in (4, 5): kind = np.where((rgb[:, 0] > rgb[:, 1]*1.2) & (rgb[:, 0] > rgb[:, 2]*1.3) & (lum > .12), SKIN, kind)
        if m['group'] == TORSO: group[np.abs(pos[:, 0] + .03) > 1.15] = ARMOUR
        rec = np.zeros(len(pos), [('p', '<i2', 3), ('n', 'i1', 3), ('g', 'i1', 3), ('c', 'u1', 3), ('a', 'u1'), ('s', 'u1'), ('k', 'u1'), ('r', 'u1'), ('x', 'u1')])
        rec['p'] = np.rint(pos*4096); rec['n'] = np.rint(n*127); rec['g'] = np.rint(geo*127); rec['c'] = np.rint(rgb.clip(0, 1)*255)
        rec['a'] = np.rint(ao*cavity*255); rec['s'] = np.rint(shade*255); rec['k'] = kind*16 + group; rec['r'] = round(space/UNIT*255)
        rec['x'] = np.floor((level + rng.random(len(pos))*.999)/(LEVELS + 1)*255); out.append(rec)
        print(f'mesh {mi} group {m["group"]}: {len(rec)} dots, texture {size}px, ao {ao.mean():.2f}', flush=True)

    # Depth-only occluder with 16-bit indices.
    corners = []
    for m in parts:
        tri = m['v'][m['f']]; mid = tri.mean(1); group = np.full(len(tri), m['group'])
        if m['group'] == TORSO: group[np.abs(mid[:, 0] + .03) > 1.15] = ARMOUR
        corners.append(np.column_stack([np.rint(tri.reshape(-1, 3)*4096).clip(-32767, 32767), np.repeat(group, 3)]))
    verts, index = np.unique(np.concatenate(corners).astype('<i2'), axis=0, return_inverse=True); index = index.reshape(-1, 3)
    assert len(verts) < 65536, 'occluder too large for 16-bit indices'
    index = index[(index[:, 0] != index[:, 1]) & (index[:, 1] != index[:, 2]) & (index[:, 0] != index[:, 2])]
    index = index[np.unique(np.sort(index, 1), axis=0, return_index=True)[1]]
    print('occluder', len(verts), 'vertices', len(index), 'triangles', flush=True)
    np.savez(CACHE / 'doom.npz', dots=np.concatenate(out), verts=verts, index=index.astype('<u2'))


def model_sample(im, uv):
    h, w = im.shape[:2]; x = uv[:, 0] % 1 * w - .5; y = uv[:, 1] % 1 * h - .5
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int); fx = (x - x0)[:, None]; fy = (y - y0)[:, None]
    p = lambda a, b: im[b % h, a % w]
    return (p(x0, y0)*(1-fx) + p(x0+1, y0)*fx)*(1-fy) + (p(x0, y0+1)*(1-fx) + p(x0+1, y0+1)*fx)*fy


def page():
    """Write the cached dots into template.html -> index.html.
    File order: the face (eyes, mask, hood) first, then the rest; each coarse to fine, so the page
    can stop at the finest dot it can show at the current distance."""
    doom = np.load(CACHE / 'doom.npz'); d = doom['dots']
    face = lambda r: (r['k'] % 16 <= MASK) | (r['k'] % 16 == HOOD)
    reach = lambda r: r['r']/255*UNIT * RATIO**(LEVELS - r['x']/255*(LEVELS + 1))
    d = d[np.lexsort((-reach(d), ~face(d)))]
    b64 = lambda x: base64.b64encode(x.tobytes()).decode()
    values = {'DOTS': b64(d), 'FACE_END': str(int(face(d).sum())), 'OCC': b64(doom['verts']), 'IDX': b64(doom['index']),
              'UNIT': str(UNIT), 'LEVELS': f'{LEVELS}.0', 'RATIO': str(RATIO)}
    html = (HERE / 'template.html').read_text(encoding='utf-8')
    for key, value in values.items():
        assert f'__{key}__' in html, key
        html = html.replace(f'__{key}__', value)
    (HERE / 'index.html').write_text(html, encoding='utf-8')
    print(f'{len(d)} dots ({int(face(d).sum())} face), {len(html)/1e6:.1f} MB')


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    if '--page' not in sys.argv:
        bake()
    page()
