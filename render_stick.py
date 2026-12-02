"""Render joints [T, 22, 3] or [N, T, 22, 3] as a stick-figure MP4. See README, section 5."""
import argparse

import imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

CHAINS = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
COLORS = ['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#17becf']


def render(J, out, fps=30, fixed_camera=False):
    J = np.asarray(J, dtype=np.float32).copy()
    if J.ndim == 3: J = J[None]
    N, T = J.shape[:2]
    ctr = J[:, :, 0, [0, 2]].mean(0)
    if fixed_camera: ctr = np.broadcast_to(ctr.mean(0), ctr.shape)
    J[..., [0, 2]] -= ctr[None, :, None, :]
    r = float(np.clip(2 * np.abs(J[:, :, 0, [0, 2]]).max() + 1.2, 2.5, 6.0))
    fig = plt.figure(figsize=(5, 5), dpi=96); ax = fig.add_subplot(111, projection='3d'); ax.view_init(elev=145, azim=-90)
    ax.set_xlim3d([-r / 2, r / 2]); ax.set_ylim3d([0, r]); ax.set_zlim3d([-r / 2, r / 2]); ax.axis('off')
    try: ax.set_box_aspect(None, zoom=1.6)
    except (AttributeError, TypeError): ax.dist = 6.5
    floor = Poly3DCollection([[[-r, 0, -r], [-r, 0, r], [r, 0, r], [r, 0, -r]]]); floor.set_facecolor((0.5, 0.5, 0.5, 0.3))
    ax.add_collection3d(floor); fig.subplots_adjust(0, 0, 1, 1)
    lines = [[ax.plot(J[i, 0, c, 0], J[i, 0, c, 1], J[i, 0, c, 2], lw=2, color=COLORS[i % 8])[0] for c in CHAINS] for i in range(N)]
    with imageio.get_writer(out, fps=fps, codec='libx264', macro_block_size=8) as w:
        for t in range(T):
            for i in range(N):
                for c, l in zip(CHAINS, lines[i]): l.set_data_3d(J[i, t, c, 0], J[i, t, c, 1], J[i, t, c, 2])
            fig.canvas.draw(); w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('joints'); ap.add_argument('out'); ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--fixed_camera', action='store_true')
    a = ap.parse_args()
    render(np.load(a.joints), a.out, a.fps, a.fixed_camera); print('saved', a.out)
