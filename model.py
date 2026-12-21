"""Minimal glTF reader for the bake: posed (skinned) vertices and textures."""
import io, json, struct
from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

def unit(v): return v / np.maximum(1e-12, np.linalg.norm(v, axis=1, keepdims=True))

def local(node):
    if 'matrix' in node: return np.array(node['matrix']).reshape(4, 4).T
    x, y, z, w = node.get('rotation', (0, 0, 0, 1)); m = np.eye(4)
    m[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                 [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                 [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    m[:3, :3] *= np.array(node.get('scale', (1, 1, 1))); m[:3, 3] = node.get('translation', (0, 0, 0))
    return m

class Model:
    def __init__(self, path):
        blob = Path(path).read_bytes(); length = struct.unpack_from('<I', blob, 12)[0]
        self.g = g = json.loads(blob[20:20 + length]); self.data = memoryview(blob)[28 + length:]; self.images = {}
        world = {}; stack = [(n, np.eye(4)) for n in g['scenes'][g.get('scene', 0)]['nodes']]
        while stack:
            i, parent = stack.pop(); world[i] = parent @ local(g['nodes'][i])
            stack += [(c, world[i]) for c in g['nodes'][i].get('children', [])]
        self.world = world
        # each mesh uses its own skin (this export has helper skins before the main skeleton)
        self.skin_bones = [np.array([world[j] for j in s['joints']]) @ self.accessor(s['inverseBindMatrices']).reshape(-1, 4, 4).transpose(0, 2, 1) for s in g['skins']]
        self.mesh_node = {n['mesh']: i for i, n in enumerate(g['nodes']) if 'mesh' in n}

    def accessor(self, index):
        a = self.g['accessors'][index]; v = self.g['bufferViews'][a['bufferView']]
        dtype = np.dtype({5126: '<f4', 5125: '<u4', 5123: '<u2', 5121: 'u1'}[a['componentType']])
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']]
        return np.ndarray((a['count'], width), dtype=dtype, buffer=self.data,
                          offset=v.get('byteOffset', 0) + a.get('byteOffset', 0),
                          strides=(v.get('byteStride', dtype.itemsize * width), dtype.itemsize)).copy()

    def mesh(self, mi):
        """Posed vertices, normals, tangents, uvs, faces and material of one mesh."""
        p = self.g['meshes'][mi]['primitives'][0]; at = p['attributes']
        node = self.g['nodes'][self.mesh_node[mi]]
        if 'WEIGHTS_0' in at and 'skin' in node:
            w = self.accessor(at['WEIGHTS_0']).astype(np.float64); w = w / w.sum(1, keepdims=True)
            m = (self.skin_bones[node['skin']][self.accessor(at['JOINTS_0']).astype(int)] * w[:, :, None, None]).sum(1)
        else:
            m = np.repeat(self.world[self.mesh_node[mi]][None], len(self.accessor(at['POSITION'])), 0)
        turn = lambda v: unit(np.einsum('nij,nj->ni', m[:, :3, :3], v))
        tangent = self.accessor(at['TANGENT']) if 'TANGENT' in at else None
        return dict(v=np.einsum('nij,nj->ni', m[:, :3, :3], self.accessor(at['POSITION'])) + m[:, :3, 3],
                    n=turn(self.accessor(at['NORMAL'])), t=None if tangent is None else turn(tangent[:, :3]),
                    s=None if tangent is None else tangent[:, 3:4], uv=self.accessor(at['TEXCOORD_0']),
                    f=self.accessor(p['indices']).reshape(-1, 3).astype(int), mat=self.g['materials'][p['material']])

    def image(self, index, size):
        """Texture filtered to about one texel per dot; finer maps alias into noise."""
        if (index, size) not in self.images:
            im = self.g['images'][self.g['textures'][index]['source']]; v = self.g['bufferViews'][im['bufferView']]; o = v.get('byteOffset', 0)
            im = Image.open(io.BytesIO(self.data[o:o + v['byteLength']])).convert('RGB')
            if im.width > size: im = im.resize((size, max(1, im.height * size // im.width)), Image.BOX)
            self.images[index, size] = np.asarray(im, np.float32) / 255
        return self.images[index, size]
