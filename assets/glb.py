"""Minimal GLB reader: flattens a glTF 2.0 binary into world-space triangles per material.

Only what the street needs: node transforms (matrix or TRS), triangle primitives, POSITION, NORMAL,
TEXCOORD_0, indices, materials (pbrMetallicRoughness base colour + normal map + alpha mode) and the
embedded images. No skins, morphs or animation (first frame only).
"""
import json
import struct

import numpy as np

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


class Glb:
    def __init__(self, path):
        b = open(path, 'rb').read()
        magic, ver, total = struct.unpack('<4sII', b[:12])
        assert magic == b'glTF' and ver == 2, path
        off = 12
        self.bin = b''
        while off < total:
            ln, typ = struct.unpack('<I4s', b[off:off + 8])
            chunk = b[off + 8:off + 8 + ln]
            if typ == b'JSON':
                self.j = json.loads(chunk)
            elif typ == b'BIN\x00':
                self.bin = chunk
            off += 8 + ln
        self.path = path

    def view(self, i):
        v = self.j['bufferViews'][i]
        o = v.get('byteOffset', 0)
        return self.bin[o:o + v['byteLength']], v.get('byteStride')

    def acc(self, i):
        a = self.j['accessors'][i]
        n, comp = a['count'], NC[a['type']]
        dt = np.dtype(CT[a['componentType']])
        if 'bufferView' not in a:
            out = np.zeros((n, comp), dt)
        else:
            raw, stride = self.view(a['bufferView'])
            o = a.get('byteOffset', 0)
            esz = dt.itemsize * comp
            if stride and stride != esz:
                arr = np.ndarray((n, comp), dt, raw, o, (stride, dt.itemsize))
                out = np.array(arr)
            else:
                out = np.frombuffer(raw, dt, n * comp, o).reshape(n, comp).copy()
        if a.get('normalized') and dt.kind in 'iu':
            out = out.astype(np.float32) / np.iinfo(dt).max
        if 'sparse' in a:
            s = a['sparse']
            ib, _ = self.view(s['indices']['bufferView'])
            idx = np.frombuffer(ib, CT[s['indices']['componentType']], s['count'], s['indices'].get('byteOffset', 0))
            vb, _ = self.view(s['values']['bufferView'])
            val = np.frombuffer(vb, dt, s['count'] * comp, s['values'].get('byteOffset', 0)).reshape(-1, comp)
            out = out.copy()
            out[idx] = val
        return out

    def image_bytes(self, i):
        im = self.j['images'][i]
        if 'bufferView' in im:
            return self.view(im['bufferView'])[0]
        raise ValueError('external image ' + str(im.get('uri', ''))[:40])

    def texture_image(self, tex_index):
        if tex_index is None:
            return None
        t = self.j['textures'][tex_index]
        src = t.get('source')
        if src is None:
            for ext in t.get('extensions', {}).values():
                if 'source' in ext:
                    src = ext['source']
        return src

    @staticmethod
    def node_matrix(n):
        if 'matrix' in n:
            return np.array(n['matrix'], np.float64).reshape(4, 4).T
        t = np.array(n.get('translation', [0, 0, 0]), np.float64)
        q = np.array(n.get('rotation', [0, 0, 0, 1]), np.float64)
        s = np.array(n.get('scale', [1, 1, 1]), np.float64)
        x, y, z, w = q
        r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        m = np.eye(4)
        m[:3, :3] = r * s
        m[:3, 3] = t
        return m

    def mesh_instances(self):
        """(mesh index, world matrix, node name) for every node that has a mesh."""
        j = self.j
        scene = j['scenes'][j.get('scene', 0)]
        out = []
        stack = [(n, np.eye(4)) for n in scene['nodes']]
        while stack:
            ni, pm = stack.pop()
            n = j['nodes'][ni]
            m = pm @ self.node_matrix(n)
            if 'mesh' in n:
                out.append((n['mesh'], m, n.get('name', '')))
            for c in n.get('children', []):
                stack.append((c, m))
        return out

    def triangles(self):
        """yields dict(mat, P[n,3,3], N[n,3,3], UV[n,3,2], node) in world space (glTF y-up metres)."""
        cache = {}
        for mi, m, name in self.mesh_instances():
            for pi, prim in enumerate(self.j['meshes'][mi]['primitives']):
                if prim.get('mode', 4) != 4:
                    continue
                key = (mi, pi)
                if key not in cache:
                    at = prim['attributes']
                    P = self.acc(at['POSITION']).astype(np.float64)
                    N = self.acc(at['NORMAL']).astype(np.float64) if 'NORMAL' in at else None
                    UV = self.acc(at['TEXCOORD_0']).astype(np.float32) if 'TEXCOORD_0' in at else np.zeros((len(P), 2), np.float32)
                    I = self.acc(prim['indices']).astype(np.int64).ravel() if 'indices' in prim else np.arange(len(P))
                    I = I[:len(I) // 3 * 3].reshape(-1, 3)
                    cache[key] = (P, N, UV, I)
                P, N, UV, I = cache[key]
                Pw = P @ m[:3, :3].T + m[:3, 3]
                if np.linalg.det(m[:3, :3]) < 0:
                    I = I[:, ::-1]
                tp = Pw[I]
                if N is not None:
                    nm = np.linalg.inv(m[:3, :3]).T
                    Nw = N @ nm.T
                    Nw /= np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
                    tn = Nw[I]
                else:
                    fn = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
                    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
                    tn = np.repeat(fn[:, None, :], 3, axis=1)
                yield dict(mat=prim.get('material', -1), P=tp, N=tn, UV=UV[I], node=name)
