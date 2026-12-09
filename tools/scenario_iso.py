#!/usr/bin/env python3
"""Isometric sketch of the experimental scenario (vertical). Writes tools/scenario.svg.

The PlaDyPos drawing is taken from ~/Documents/usv_frames.svg (everything before the body-frame arrows)."""
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
USV_SRC = Path.home() / 'Documents' / 'usv_frames.svg'

W, H = 820, 950
S = 16.5                       # px per metre
OX, OY = 382.0, 345.0          # screen position of the pool back corner at the surface
C30 = math.cos(math.pi / 6)
L, B, D = 23.0, 19.0, 14.0      # basin
DK = 3.0                       # deck width behind the basin
HW = 14.0                      # hall wall height

BLUE, RED, GREEN = '#3A7FC4', '#D7262E', '#2BA84A'
COMM = '#E2B100'


def P(x, y, z=0.0):
    return OX + (x - y) * C30 * S, OY + (x + y) * 0.5 * S - z * S


def poly(pts, **kw):
    a = ' '.join(f'{x:.1f},{y:.1f}' for x, y in (P(*p) for p in pts))
    attrs = ' '.join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<polygon points="{a}" {attrs}/>'


def text(x, y, s, size=17, anchor='start', color='#1A1E23', weight='bold'):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{color}" '
            f'text-anchor="{anchor}">{s}</text>')


def usv_body():
    t = USV_SRC.read_text()
    i = re.search(r'<line[^>]*stroke="white" stroke-width="9"', t).start()
    return t[t.index('>') + 1:i]


def qualisys(x, y, ang, k=1.0):
    """Wall-mounted motion-capture camera at screen (x, y), lens turned by ang degrees."""
    leds = ''.join(f'<circle cx="{17 + 9.5 * math.cos(k * math.pi / 4):.1f}" cy="{9.5 * math.sin(k * math.pi / 4):.1f}" '
                   f'r="1.6" fill="#FF5A5A"/>' for k in range(8))
    return (f'<g transform="translate({x:.1f},{y:.1f}) rotate({ang:.1f}) scale({k})">'
            f'<rect x="-14" y="-10" width="30" height="20" rx="3" fill="#2E343B"/>'
            f'<rect x="-18" y="-4" width="6" height="8" fill="#5C6670"/>'
            f'<circle cx="17" cy="0" r="12.5" fill="#1A1E23"/>{leds}'
            f'<circle cx="17" cy="0" r="6" fill="#30455C" stroke="#7D8893" stroke-width="1.2"/></g>')


def bluerov(cx, cy, k=0.72):
    return f'''<g transform="translate({cx:.1f},{cy:.1f}) scale({k})">
    <rect x="-82" y="-30" width="164" height="60" rx="8" fill="#23272D"/>
    <rect x="-74" y="-24" width="148" height="18" rx="4" fill="#1E5AA8"/>
    <rect x="-55" y="-4" width="110" height="24" rx="12" fill="url(#tube)" stroke="#6F7B87" stroke-width="1"/>
    <ellipse cx="-58" cy="8" rx="6" ry="12" fill="#BFD8EE" stroke="#6F7B87"/>
    <rect x="-98" y="-14" width="18" height="26" rx="4" fill="#111418"/>
    <rect x="80" y="-14" width="18" height="26" rx="4" fill="#111418"/>
    <rect x="-70" y="30" width="30" height="10" rx="3" fill="#111418"/>
    <rect x="40" y="30" width="30" height="10" rx="3" fill="#111418"/>
    <rect x="-20" y="-40" width="40" height="10" rx="3" fill="#111418"/></g>'''


def overhead(x, y):
    """Single camera hanging above the basin, lens pointing down."""
    return (f'<rect x="{x - 3:.1f}" y="0" width="6" height="{y - 14:.1f}" fill="#5C6670"/>'
            f'<rect x="{x - 32:.1f}" y="{y - 22:.1f}" width="64" height="26" rx="5" fill="#2E343B"/>'
            f'<rect x="{x - 24:.1f}" y="{y - 18:.1f}" width="48" height="6" rx="2" fill="#4B545E"/>'
            f'<circle cx="{x:.1f}" cy="{y + 6:.1f}" r="10" fill="#1A1E23" stroke="#7D8893" stroke-width="2"/>'
            f'<circle cx="{x:.1f}" cy="{y + 6:.1f}" r="4" fill="{BLUE}"/>')


def server(x, y):
    """Iso rack standing on the deck at world (x, y)."""
    w, d, h = 1.2, 1.2, 3.2
    top = poly([(x, y, h), (x + w, y, h), (x + w, y + d, h), (x, y + d, h)], fill='#4B545E')
    fr = poly([(x + w, y, 0), (x + w, y + d, 0), (x + w, y + d, h), (x + w, y, h)], fill='#2E343B')
    sd = poly([(x, y + d, 0), (x + w, y + d, 0), (x + w, y + d, h), (x, y + d, h)], fill='#3A424B')
    slots = ''.join(poly([(x + w, y + 0.15, z), (x + w, y + d - 0.15, z), (x + w, y + d - 0.15, z + 0.35),
                          (x + w, y + 0.15, z + 0.35)], fill='#3FA2E8') for z in (0.5, 1.1, 1.7, 2.3))
    return top + fr + sd + slots


def laptop(x, y):
    base = poly([(x, y, 0.9), (x + 1.3, y, 0.9), (x + 1.3, y + 1.7, 0.9), (x, y + 1.7, 0.9)], fill='#C9D0D7',
                stroke='#5E6873', stroke_width=0.8)
    scr = poly([(x, y, 0.9), (x, y + 1.7, 0.9), (x, y + 1.7, 2.1), (x, y, 2.1)], fill='#2E343B')
    gl = poly([(x + 0.02, y + 0.12, 1.0), (x + 0.02, y + 1.58, 1.0), (x + 0.02, y + 1.58, 2.0),
               (x + 0.02, y + 0.12, 2.0)], fill='#9CC6EA')
    table = poly([(x - 0.3, y - 0.3, 0.9), (x + 1.6, y - 0.3, 0.9), (x + 1.6, y + 2.0, 0.9), (x - 0.3, y + 2.0, 0.9)],
                 fill='#8E959D')
    legs = ''.join(f'<line x1="{P(a, b, 0)[0]:.1f}" y1="{P(a, b, 0)[1]:.1f}" x2="{P(a, b, 0.9)[0]:.1f}" '
                   f'y2="{P(a, b, 0.9)[1]:.1f}" stroke="#5E6873" stroke-width="2"/>'
                   for a, b in ((x + 1.5, y - 0.2), (x + 1.5, y + 1.9), (x - 0.2, y + 1.9)))
    return legs + table + base + scr + gl


def main():
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" '
         f'height="{H}" viewBox="0 0 {W} {H}" font-family="Arial, Helvetica, sans-serif">']
    o.append('''<defs>
  <linearGradient id="tube" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#F4F7FA"/>
    <stop offset="0.5" stop-color="#C9D2DB"/><stop offset="1" stop-color="#9AA6B2"/></linearGradient>
  <linearGradient id="wfront" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#5FA8E0" stop-opacity="0.80"/>
    <stop offset="1" stop-color="#1D4680" stop-opacity="0.92"/></linearGradient>
  <linearGradient id="wside" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#4E95D2" stop-opacity="0.82"/>
    <stop offset="1" stop-color="#173B6E" stop-opacity="0.94"/></linearGradient>
  <linearGradient id="proj" x1="0" y1="1" x2="0" y2="0"><stop offset="0" stop-color="#9BE3AE" stop-opacity="0.95"/>
    <stop offset="1" stop-color="#E9FFF0" stop-opacity="0.45"/></linearGradient>
  <linearGradient id="wallg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#D4DCE3"/>
    <stop offset="1" stop-color="#EEF2F5"/></linearGradient>
  <filter id="white" x="0" y="0" width="1" height="1" filterUnits="objectBoundingBox">
    <feFlood flood-color="#FFFFFF"/><feComposite in2="SourceAlpha" operator="in"/></filter>
</defs>''')
    o.append(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')

    # hall walls behind the basin
    o.append(poly([(-DK, -DK, 0), (L, -DK, 0), (L, -DK, HW), (-DK, -DK, HW)], fill='url(#wallg)', stroke='#9AA4AE',
                  stroke_width=1))
    o.append(poly([(-DK, -DK, 0), (-DK, B, 0), (-DK, B, HW), (-DK, -DK, HW)], fill='#E3E9EE', stroke='#9AA4AE',
                  stroke_width=1))

    # basin block (deck on top, cut at the front planes x = L and y = B)
    o.append(poly([(-DK, -DK, 0), (L, -DK, 0), (L, 0, 0), (0, 0, 0), (0, B, 0), (-DK, B, 0)], fill='#C3C8CE',
                  stroke='#8E959D', stroke_width=1))
    # inner back walls and floor of the basin (seen through the water)
    o.append(poly([(0, 0, 0), (L, 0, 0), (L, 0, -D), (0, 0, -D)], fill='#BFE0F5'))
    o.append(poly([(0, 0, 0), (0, B, 0), (0, B, -D), (0, 0, -D)], fill='#A9D3EF'))
    o.append(poly([(0, 0, -D), (L, 0, -D), (L, B, -D), (0, B, -D)], fill='#9CC9EA'))

    # leader below the surface, to one side of the follower, and its vertical projection
    xa, ya, za = 16.5, 4.5, -10.5
    rx, ry = P(xa, ya, za)
    sx, sy = P(xa, ya, 0)
    o.append(f'<polygon points="{rx - 9:.1f},{ry - 26:.1f} {rx + 9:.1f},{ry - 26:.1f} {sx + 24:.1f},{sy:.1f} '
             f'{sx - 24:.1f},{sy:.1f}" fill="url(#proj)"/>')
    o.append(bluerov(rx, ry))
    qcams = [(P(x, 0, -0.9), 120) for x in (4.0, 11.5, 19.0)] + [(P(0, y, -0.9), 60) for y in (6.0, 13.0)]
    for (qx, qy), _ in qcams:
        o.append(f'<polygon points="{qx:.1f},{qy:.1f} {rx - 70:.1f},{ry + 20:.1f} {rx + 70:.1f},{ry - 20:.1f}" '
                 f'fill="#FFFFFF" fill-opacity="0.10"/>')
    for (qx, qy), ang in qcams:
        o.append(qualisys(qx, qy, ang, 0.75))

    # water: front cut faces and surface
    o.append(poly([(0, B, 0), (L, B, 0), (L, B, -D), (0, B, -D)], fill='url(#wfront)'))
    o.append(poly([(L, 0, 0), (L, B, 0), (L, B, -D), (L, 0, -D)], fill='url(#wside)'))
    o.append(poly([(0, 0, 0), (L, 0, 0), (L, B, 0), (0, B, 0)], fill='#8CC4EC', fill_opacity=0.55,
                  stroke='#E6F3FC', stroke_width=1.5))
    # concrete cut faces
    o.append(poly([(-DK, B, 0), (0, B, 0), (0, B, -D), (L, B, -D), (L, B, -D - 1), (-DK, B, -D - 1)],
                  fill='#9AA1A9', stroke='#6F7780', stroke_width=1))
    o.append(poly([(L, -DK, 0), (L, 0, 0), (L, 0, -D), (L, B, -D), (L, B, -D - 1), (L, -DK, -D - 1)],
                  fill='#858D96', stroke='#6F7780', stroke_width=1))
    o.append(f'<line x1="{rx:.1f}" y1="{ry - 26:.1f}" x2="{sx:.1f}" y2="{sy:.1f}" stroke="#1E7A35" '
             f'stroke-width="1.6" stroke-dasharray="6 5"/>')

    # projected leader pose on the surface
    o.append(f'<ellipse cx="{sx:.1f}" cy="{sy:.1f}" rx="27" ry="15" fill="{GREEN}" fill-opacity="0.30" '
             f'stroke="{GREEN}" stroke-width="2" stroke-dasharray="7 4"/>')
    hx, hy = P(xa + 1.5, ya, 0)
    o.append(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" stroke="#1E7A35" stroke-width="2.2"/>')
    o.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3" fill="#1E7A35"/>')

    # follower: PlaDyPos sitting at the surface, thrusters slightly submerged
    k = 0.29
    ux, uy = P(6.0, 9.5, 0)
    vx, vy = 794.0, 300.0                        # reference point of the drawing (hull at the waterline)
    tr = f'translate({ux - vx * k:.1f},{uy - vy * k:.1f}) scale({k})'
    o.append(f'<g id="usv" transform="{tr}">{usv_body()}</g>')
    # submerged tint, drawn only over the thruster pods
    pods = [(470, 300, 100, 60), (1035, 362, 85, 70), (680, 455, 95, 70)]
    o.append(f'<clipPath id="podclip"><g transform="{tr}">' +
             ''.join(f'<rect x="{a}" y="{b}" width="{c}" height="{d}"/>' for a, b, c, d in pods) +
             '</g></clipPath>')
    o.append(f'<g clip-path="url(#podclip)" opacity="0.55"><use xlink:href="#usv" href="#usv" '
             f'filter="url(#tint)"/></g>')
    o.append('<defs><filter id="tint" x="0" y="0" width="1" height="1" filterUnits="objectBoundingBox">'
             '<feFlood flood-color="#5FA8E0"/><feComposite in2="SourceAlpha" operator="in"/></filter></defs>')

    # single overhead camera that measures the pose of PlaDyPos
    ocx, ocy = P(L / 2, B / 2, 15.5)
    pts = [P(0, B, 0), P(L, B, 0), P(L, 0, 0)]
    fov = (f'<polygon points="{ocx - 6:.1f},{ocy + 14:.1f} {pts[0][0]:.1f},{pts[0][1]:.1f} {pts[1][0]:.1f},'
           f'{pts[1][1]:.1f} {pts[2][0]:.1f},{pts[2][1]:.1f} {ocx + 6:.1f},{ocy + 14:.1f}" fill="#CFE3F5" '
           f'fill-opacity="0.30"/>')
    fov += ''.join(f'<line x1="{ocx:.1f}" y1="{ocy + 14:.1f}" x2="{X:.1f}" y2="{Y:.1f}" stroke="#9DB8D2" '
                   f'stroke-width="1" stroke-dasharray="5 4"/>' for X, Y in (P(0, 0, 0), *pts))
    o.insert(o.index(next(s for s in o if 'fill="url(#wfront)"' in s)) + 3, fov)
    o.append(overhead(ocx, ocy))

    # edge server and ground station on the deck
    o.append(server(-2.4, 13.0))
    o.append(laptop(-2.2, 16.4))

    # communication
    s1 = P(-1.8, 13.6, 3.2)
    o.append(f'<polyline points="{ocx - 32:.1f},{ocy - 9:.1f} {s1[0]:.1f},{ocy - 9:.1f} '
             f'{s1[0]:.1f},{s1[1]:.1f}" fill="none" stroke="{COMM}" stroke-width="2.4"/>')
    lp = P(-1.6, 17.2, 2.1)
    o.append(f'<line x1="{s1[0]:.1f}" y1="{s1[1] + 30:.1f}" x2="{lp[0]:.1f}" y2="{lp[1]:.1f}" stroke="{COMM}" '
             f'stroke-width="2.4"/>')

    # labels
    o.append(text(ocx + 44, ocy - 2, 'Overhead camera', 18, 'start'))
    qa = P(19.0, 0, -0.9)
    lab = P(15.5, -DK, 4.2)
    o.append(f'<line x1="{lab[0] + 40:.1f}" y1="{lab[1] + 6:.1f}" x2="{qa[0] - 2:.1f}" y2="{qa[1] - 10:.1f}" '
             f'stroke="#1A1E23" stroke-width="1.1"/>')
    o.append(text(lab[0] + 40, lab[1] - 18, 'Motion-capture', 16, 'middle'))
    o.append(text(lab[0] + 40, lab[1], 'cameras (underwater)', 16, 'middle'))
    o.append(text(s1[0] - 30, s1[1] - 48, 'Edge server', 16, 'start'))
    o.append(text(lp[0] - 6, lp[1] + 62, 'Ground station', 16, 'middle'))
    o.append(text(ux - 4, uy + 90, 'PlaDyPos', 15, 'middle'))
    o.append(text(sx - 36, sy + 11, 'Projected pose', 15, 'end', '#FFFFFF'))
    o.append(text(rx + 66, ry + 11, 'BlueROV2', 17, 'start', '#FFFFFF'))

    o.append('</svg>')
    (HERE / 'scenario.svg').write_text('\n'.join(o))


if __name__ == '__main__':
    main()
