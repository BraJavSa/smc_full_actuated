#!/usr/bin/env python3
"""Overhead camera photos with the pose of PlaDyPos (AprilTag 36h11, id 285) estimated by PnP and its FRD body axes.

The photos are browser captures of the camera stream, so the 2048x2048 image is shown scaled and shifted; the tag
corners are mapped back to the original pixels and processed as in pladypos/visual_tag_estimator.py ("plane" mode),
position from the corners on the tag plane at the known depth and heading from IPPE PnP, with the body frame level."""
from pathlib import Path

import cv2
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from pupil_apriltags import Detector

IMG = Path(__file__).resolve().parent.parent / 'paper_overleaf' / 'images'
K = np.array([[1109.207609712391, 0, 1019.426843076671],
              [0, 1114.480046638150, 1033.486904196278],
              [0, 0, 1]])
DIST = np.array([-0.1268312444881338, 0.04624447483590838, -0.0006651708835886797, -0.0003698069893855444, 0.0])
SENSOR = 2048
TAG_ID, TAG_SIZE, PLANE_DEPTH = 285, 0.395, 8.06
AXIS = 1.0
UP = 3
R_SRC, R_DST, C_DST = 120, 430, np.array([1180.0, 960.0])   # zoom circles [px of the upscaled view]
plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'STIXGeneral'})
HALO = [pe.withStroke(linewidth=2.2, foreground='white')]
COLORS = {'x': '#D7262E', 'y': '#2BA84A', 'z': '#3A7FC4'}


def view_geometry(gray):
    cols = np.where(gray.max(axis=0) > 30)[0]
    x0, w = cols.min(), cols.max() - cols.min() + 1
    return x0, w / SENSOR, w


def detect(gray):
    big = cv2.resize(gray, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
    det = Detector(families='tag36h11', quad_decimate=1.0, refine_edges=1, decode_sharpening=0.5)
    tags = [t for t in det.detect(big) if t.tag_id == TAG_ID]
    if not tags:
        raise RuntimeError('tag not found')
    return (tags[0].corners[[1, 0, 3, 2]] + 0.5) / UP - 0.5


def solve(corners_orig):
    h = TAG_SIZE / 2
    obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, corners_orig, K, DIST, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    i = int(np.argmin([cv2.Rodrigues(r)[0][2, 2] for r in rvecs]))
    return rvecs[i], tvecs[i]


def enhance(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = (255 * (l / 255.0) ** 0.8).astype(np.uint8)
    l = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)


def figure(name, out, rows=None):
    bgr = cv2.imread(str(IMG / name))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    x0, s, w = view_geometry(gray)
    c = detect(gray)
    to_orig = lambda p: np.c_[(p[:, 0] - x0 + 0.5) / s - 0.5, (p[:, 1] + 0.5) / s - 0.5]
    to_view = lambda p: np.c_[(p[:, 0] + 0.5) * s - 0.5, (p[:, 1] + 0.5) * s - 0.5] * UP
    co = to_orig(c)
    rvec, _ = solve(co)
    R = cv2.Rodrigues(rvec)[0] @ np.diag([1, -1, -1])
    psi = np.arctan2(R[1, 0], R[0, 0])
    n = cv2.undistortPoints(co.reshape(-1, 1, 2), K, DIST).reshape(-1, 2)
    o3 = np.r_[PLANE_DEPTH * n.mean(axis=0), PLANE_DEPTH]
    Rz = np.array([[np.cos(psi), -np.sin(psi), 0], [np.sin(psi), np.cos(psi), 0], [0, 0, 1]])
    pts = np.vstack([o3, o3 + AXIS * Rz.T])
    proj = to_view(cv2.projectPoints(pts, np.zeros(3), np.zeros(3), K, DIST)[0].reshape(-1, 2))
    print(f'{name}: position {o3[:2].round(3)} m in the camera frame, heading {psi:.3f} rad, '
          f'tilt from PnP {np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))):.1f} deg')

    rgb = enhance(bgr[:, x0:x0 + w])
    rgb = cv2.resize(rgb, None, fx=UP, fy=UP, interpolation=cv2.INTER_LANCZOS4)
    H, W = rgb.shape[:2]
    r0, r1 = rows or (0, H)
    fig = plt.figure(figsize=(3.5, 3.5 * (r1 - r0) / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb)
    ax.set_axis_off()
    o = proj[0]
    m = R_DST / R_SRC
    a = np.arctan2(*(C_DST - o)[::-1])
    b = np.arccos((R_SRC - R_DST) / np.linalg.norm(C_DST - o))
    for g in (a + b, a - b):
        u = np.array([np.cos(g), np.sin(g)])
        ax.plot(*np.c_[o + R_SRC * u, C_DST + R_DST * u], color='white', lw=0.8)
    ax.add_patch(Circle(o, R_SRC, fill=False, ec='white', lw=1.0))
    i0, j0 = np.floor(o - R_SRC).astype(int)
    crop = rgb[j0:j0 + 2 * R_SRC + 2, i0:i0 + 2 * R_SRC + 2]
    crop = cv2.resize(crop, None, fx=m, fy=m, interpolation=cv2.INTER_LANCZOS4)
    e0 = C_DST + m * (np.array([i0, j0]) - 0.5 - o)
    e1 = e0 + np.array(crop.shape[1::-1])
    im = ax.imshow(crop, extent=(e0[0], e1[0], e1[1], e0[1]), interpolation='none')
    disk = Circle(C_DST, R_DST, transform=ax.transData)
    im.set_clip_path(disk)
    ax.add_patch(Circle(C_DST, R_DST, fill=False, ec='white', lw=1.5))
    v = proj[1:] - o
    v *= 0.62 * R_DST / np.linalg.norm(v[:2], axis=1).max()
    for d, k in zip(v, 'xyz'):
        arr = ax.annotate('', xy=C_DST + d, xytext=C_DST, arrowprops=dict(
            arrowstyle='-|>,head_length=0.55,head_width=0.25', color=COLORS[k], lw=1.6, shrinkA=0, shrinkB=0))
        arr.arrow_patch.set_path_effects(HALO)
        ax.text(*(C_DST + d + 48 * d / np.linalg.norm(d)), f'${k}_b$', color=COLORS[k], fontsize=10,
                ha='center', va='center', path_effects=HALO)
    ax.plot(*C_DST, 'o', ms=3, color='white', mec='black', mew=0.5)
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(r1 - 0.5, r0 - 0.5)
    fig.savefig(out.with_suffix('.pdf'), dpi=600)
    fig.savefig(out.with_suffix('.png'), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    for i in (1, 2):
        figure(f'pool_photo_{i}.jpg', IMG / f'pool_pose_{i}')
    figure('pool_photo_2.jpg', IMG / 'camera_view', rows=(330, 1621))
