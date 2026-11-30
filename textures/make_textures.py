# packs the poly haven scans (CC0, photogrammetry, polyhaven.com) into two raw layer stacks for city.frag:
#   albedo.raw  7 x 1024 x 1024 rgb8, srgb
#   normal.raw  7 x 1024 x 1024 rgb8, opengl normal maps
# and prints each layer's mean linear luminance (city.frag uses it to keep our own albedos)
import os
import numpy as np
from PIL import Image

here = os.path.dirname(os.path.abspath(__file__))
# layer order matters, city.frag uses these numbers. size = metres the scan covers
LAYERS = [
    ('asphalt_01', 2.08),
    ('concrete_floor_02', 2.0),
    ('red_brick_03', 1.0),
    ('beige_wall_001', 3.0),
    ('concrete_wall_003', 3.0),
    ('leafy_grass', 2.0),
    ('bark_brown_02', 1.0),
]

alb, nrm, means = [], [], []
for name, size in LAYERS:
    a = Image.open(os.path.join(here, 'src', f'{name}_diff_1k.jpg')).convert('RGB').resize((1024, 1024), Image.LANCZOS)
    n = Image.open(os.path.join(here, 'src', f'{name}_nor_gl_1k.jpg')).convert('RGB').resize((1024, 1024), Image.LANCZOS)
    arr = np.asarray(a)
    lin = np.where(arr / 255.0 <= 0.04045, arr / 255.0 / 12.92, ((arr / 255.0 + 0.055) / 1.055) ** 2.4)
    y = (lin @ np.array([0.2126, 0.7152, 0.0722])).mean()
    means.append(y)
    alb.append(arr)
    nrm.append(np.asarray(n))
np.ascontiguousarray(np.stack(alb), np.uint8).tofile(os.path.join(here, 'albedo.raw'))
np.ascontiguousarray(np.stack(nrm), np.uint8).tofile(os.path.join(here, 'normal.raw'))
print('const float TEX_Y[7] = float[7](' + ', '.join(f'{m:.4f}' for m in means) + ');')
print('const float TEX_M[7] = float[7](' + ', '.join(f'{s:.2f}' for _, s in LAYERS) + ');')
