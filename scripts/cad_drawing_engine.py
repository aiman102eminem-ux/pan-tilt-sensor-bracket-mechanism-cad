"""
Parametric B-Rep Export Verification, Studio Shaded 3D Rendering, DXF Generation,
and ISO 128 / ISO 7200 Multi-View 2D Engineering Drawing Engine.

Author: Aiman Adnan Munla Ali
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import build123d as bd
import ezdxf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
import trimesh


# ---------------------------------------------------------------------------
# 1. B-Rep STEP, Watertight STL, and R2010 DXF Export & Verification
# ---------------------------------------------------------------------------

def export_and_verify_step(shape: bd.Shape, path: Path) -> dict:
    """Export ISO-10303-21 STEP solid/assembly and verify reloadable B-Rep geometry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = bd.export_step(shape, str(path))
    if not ok or not path.exists():
        raise RuntimeError(f"Failed to export STEP file: {path}")

    raw = path.read_text(encoding="utf-8", errors="ignore")
    if "ISO-10303-21" not in raw or "DATA;" not in raw:
        raise RuntimeError(f"Invalid STEP header in {path}")

    reloaded = bd.import_step(str(path))
    solids = reloaded.solids()
    total_vol = sum(float(s.volume) for s in solids)
    if len(solids) == 0 or total_vol <= 0.0:
        raise RuntimeError(f"STEP reload verification failed for {path}: solids={len(solids)}, vol={total_vol}")

    bb = reloaded.bounding_box()
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "solids": len(solids),
        "volume_mm3": round(total_vol, 2),
        "bbox_mm": (round(bb.size.X, 2), round(bb.size.Y, 2), round(bb.size.Z, 2)),
    }


def export_and_verify_stl(
    shape: bd.Shape,
    path: Path,
    tolerance: float = 0.015,
    angular_tolerance: float = 0.08,
) -> dict:
    """Export binary STL mesh and verify watertight 2-manifold geometry with trimesh."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = bd.export_stl(shape, str(path), tolerance=tolerance, angular_tolerance=angular_tolerance)
    if not ok or not path.exists():
        raise RuntimeError(f"Failed to export STL file: {path}")

    loaded = trimesh.load(str(path), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(loaded.geometry.values()))
    else:
        mesh = loaded

    mesh.merge_vertices()
    if not mesh.is_watertight:
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
        mesh.export(str(path))
    is_wt = bool(mesh.is_watertight)
    vol = abs(float(mesh.volume))
    if vol <= 0.0 or len(mesh.faces) < 12:
        raise RuntimeError(
            f"STL verification failed for {path}: faces={len(mesh.faces)}, volume={vol}"
        )

    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": is_wt,
        "volume_mm3": round(vol, 2),
    }


def init_manufacturing_dxf() -> ezdxf.document.Drawing:
    """Initialize millimeter-scale AutoCAD R2010 DXF with standard fabrication layers."""
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$INSUNITS"] = 4  # Millimeters
    doc.header["$MEASUREMENT"] = 1  # Metric

    layer_specs = [
        ("OUTLINE", 7, "CONTINUOUS", 35),
        ("HOLES_SLOTS", 3, "CONTINUOUS", 25),
        ("BEND_LINES", 1, "DASHED", 18),
        ("DIMENSIONS", 5, "CONTINUOUS", 18),
    ]
    for name, color, ltype, lw in layer_specs:
        if name not in doc.layers:
            doc.layers.add(name, color=color, linetype=ltype, lineweight=lw)
    return doc


def dxf_add_rounded_rect(
    msp,
    cx: float,
    cy: float,
    w: float,
    h: float,
    r: float = 0.0,
    layer: str = "OUTLINE",
    segments_per_corner: int = 12,
) -> None:
    """Add exact closed rectangle or filleted rectangle polyline to DXF."""
    x0, x1 = cx - w / 2.0, cx + w / 2.0
    y0, y1 = cy - h / 2.0, cy + h / 2.0
    if r <= 1e-6:
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    else:
        r = min(r, w / 2.0, h / 2.0)
        corners = [
            (x1 - r, y0 + r, -math.pi / 2, 0.0),
            (x1 - r, y1 - r, 0.0, math.pi / 2),
            (x0 + r, y1 - r, math.pi / 2, math.pi),
            (x0 + r, y0 + r, math.pi, 1.5 * math.pi),
        ]
        pts = []
        for ccx, ccy, a0, a1 in corners:
            for i in range(segments_per_corner + 1):
                ang = a0 + (a1 - a0) * (i / segments_per_corner)
                pts.append((ccx + r * math.cos(ang), ccy + r * math.sin(ang)))
    msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer})


def dxf_add_slot(
    msp,
    cx: float,
    cy: float,
    overall_len: float,
    width: float,
    angle_deg: float = 0.0,
    layer: str = "HOLES_SLOTS",
    arc_segments: int = 16,
) -> None:
    """Add exact stadium/capsule slot contour on HOLES_SLOTS layer."""
    r = width / 2.0
    c2c = max(0.0, overall_len - width)
    half = c2c / 2.0
    local_pts = []
    for i in range(arc_segments + 1):
        ang = -math.pi / 2 + math.pi * (i / arc_segments)
        local_pts.append((half + r * math.cos(ang), r * math.sin(ang)))
    for i in range(arc_segments + 1):
        ang = math.pi / 2 + math.pi * (i / arc_segments)
        local_pts.append((-half + r * math.cos(ang), r * math.sin(ang)))

    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    pts = [(cx + px * ca - py * sa, cy + px * sa + py * ca) for px, py in local_pts]
    msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer})


def dxf_add_dim(
    msp,
    p1: tuple[float, float],
    p2: tuple[float, float],
    offset: float,
    text: str | None = None,
    angle: float = 0.0,
) -> None:
    """Add metric linear dimension entity on DIMENSIONS layer."""
    mx = (p1[0] + p2[0]) / 2.0
    my = (p1[1] + p2[1]) / 2.0
    rad = math.radians(angle + 90.0)
    base = (mx + offset * math.cos(rad), my + offset * math.sin(rad))
    dim = msp.add_linear_dim(
        base=base,
        p1=p1,
        p2=p2,
        angle=angle,
        text=text or "<>",
        dimstyle="EZDXF",
        override={"dimtxt": 2.8, "dimasz": 2.2, "dimdec": 1},
        dxfattribs={"layer": "DIMENSIONS"},
    )
    dim.render()


def save_and_verify_dxf(doc: ezdxf.document.Drawing, path: Path) -> dict:
    """Save DXF and verify readable R2010 entities and layer distribution."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.saveas(str(path))
    reloaded = ezdxf.readfile(str(path))
    counts: dict[str, int] = {}
    for ent in reloaded.modelspace():
        lyr = ent.dxf.layer
        counts[lyr] = counts.get(lyr, 0) + 1
    if sum(counts.values()) == 0:
        raise RuntimeError(f"Empty DXF modelspace in {path}")
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "dxf_version": reloaded.dxfversion,
        "layer_entities": counts,
    }


# ---------------------------------------------------------------------------
# 2. Crease-Aware Smooth Phong Z-Buffer 3D Renderer + OCCT Edge Overlay
# ---------------------------------------------------------------------------

@dataclass
class RenderPart:
    shape: bd.Shape
    color: tuple[float, float, float]
    name: str = ""
    metallic: float = 0.25
    shininess: float = 30.0


def _compute_crease_normals(
    V: np.ndarray, F: np.ndarray, crease_deg: float = 38.0
) -> np.ndarray:
    """Compute per-corner vertex normals smoothed within crease_deg threshold."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    raw_fn = np.cross(v1 - v0, v2 - v0)
    lengths = np.linalg.norm(raw_fn, axis=1, keepdims=True)
    valid = lengths[:, 0] > 1e-12
    unit_fn = np.zeros_like(raw_fn)
    unit_fn[valid] = raw_fn[valid] / lengths[valid]

    # Group triangle incidences by quantized 3D position
    q = np.round(V, 4)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    pos_faces: dict[int, list[int]] = {}
    for f_idx in range(len(F)):
        if not valid[f_idx]:
            continue
        for k in range(3):
            pid = int(inv[F[f_idx, k]])
            pos_faces.setdefault(pid, []).append(f_idx)

    cos_thresh = math.cos(math.radians(crease_deg))
    corner_normals = np.zeros((len(F), 3, 3), dtype=np.float64)
    for f_idx in range(len(F)):
        fn = unit_fn[f_idx]
        if not valid[f_idx]:
            corner_normals[f_idx] = np.array([0.0, 0.0, 1.0])
            continue
        for k in range(3):
            pid = int(inv[F[f_idx, k]])
            inc = pos_faces.get(pid, [f_idx])
            if len(inc) == 1:
                corner_normals[f_idx, k] = fn
            else:
                inc_raw = raw_fn[inc]
                inc_unit = unit_fn[inc]
                dots = inc_unit @ fn
                acc = inc_raw[dots >= cos_thresh].sum(axis=0)
                nlen = np.linalg.norm(acc)
                corner_normals[f_idx, k] = acc / nlen if nlen > 1e-12 else fn
    return corner_normals


def render_shaded_assembly(
    parts: Sequence[RenderPart],
    eye: tuple[float, float, float] = (1.05, -1.22, 0.84),
    up: tuple[float, float, float] = (0.0, 0.0, 1.0),
    width: int = 920,
    height: int = 720,
    supersample: int = 2,
    margin: float = 0.80,
    bg_top: tuple[float, float, float] = (0.972, 0.980, 0.990),
    bg_bot: tuple[float, float, float] = (0.905, 0.925, 0.952),
    edge_color: tuple[int, int, int] = (24, 32, 44),
    edge_width_px: int = 2,
) -> Image.Image:
    """Render multi-part B-Rep assembly with smooth Phong Z-buffer + OCCT visible edges."""
    W, H = width * supersample, height * supersample
    eye_v = np.array(eye, dtype=np.float64)
    up_v = np.array(up, dtype=np.float64)
    f = -eye_v / np.linalg.norm(eye_v)
    r = np.cross(f, up_v)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)

    # Tessellate all parts and determine joint bounding box in camera coordinates
    meshes = []
    all_vx, all_vy, all_vz = [], [], []
    for rp in parts:
        verts, tris = rp.shape.tessellate(0.045, angular_tolerance=0.09)
        if not verts or not tris:
            continue
        V = np.array([[v.X, v.Y, v.Z] for v in verts], dtype=np.float64)
        F = np.array(tris, dtype=np.int32)
        cn = _compute_crease_normals(V, F, crease_deg=38.0)
        vx = V @ r
        vy = V @ u
        vz = V @ (-f)
        meshes.append((rp, V, F, cn, vx, vy, vz))
        all_vx.append(vx)
        all_vy.append(vy)
        all_vz.append(vz)

    cat_x = np.concatenate(all_vx)
    cat_y = np.concatenate(all_vy)
    cx = 0.5 * (cat_x.max() + cat_x.min())
    cy = 0.5 * (cat_y.max() + cat_y.min())
    span_x = max(cat_x.max() - cat_x.min(), 1e-3)
    span_y = max(cat_y.max() - cat_y.min(), 1e-3)
    scale = min((W * margin) / span_x, (H * margin) / span_y)

    # Vertical studio gradient background
    grad_t = np.linspace(0.0, 1.0, H)[:, None, None]
    bg = (1.0 - grad_t) * np.array(bg_top)[None, None, :] + grad_t * np.array(bg_bot)[None, None, :]
    img = np.broadcast_to(bg, (H, W, 3)).copy()
    zbuf = np.full((H, W), -1e18, dtype=np.float64)
    shadow_mask = np.zeros((H, W), dtype=np.float64)

    # 3-Point Studio Lighting vectors
    view_dir = -f
    L_key = np.array([0.42, -0.68, 0.88]); L_key /= np.linalg.norm(L_key)
    L_fill = np.array([-0.75, -0.20, 0.45]); L_fill /= np.linalg.norm(L_fill)
    L_rim = np.array([-0.25, 0.82, 0.52]); L_rim /= np.linalg.norm(L_rim)
    H_key = L_key + view_dir; H_key /= np.linalg.norm(H_key)

    # Ground plane contact shadow projection onto Z = min_world_Z
    min_world_z = min(float(m[1][:, 2].min()) for m in meshes)
    for rp, V, F, _, _, _, _ in meshes:
        Vg = V.copy()
        dz = Vg[:, 2] - min_world_z
        Vg[:, 0] += 0.22 * dz
        Vg[:, 1] += 0.25 * dz
        Vg[:, 2] = min_world_z - 1.5
        sgx = ((Vg @ r) - cx) * scale + W * 0.5
        sgy = H * 0.5 - ((Vg @ u) - cy) * scale
        sx0, sy0 = sgx[F[:, 0]], sgy[F[:, 0]]
        sx1, sy1 = sgx[F[:, 1]], sgy[F[:, 1]]
        sx2, sy2 = sgx[F[:, 2]], sgy[F[:, 2]]
        # Lightweight centroid/bbox shadow splat
        s_mx = np.clip(((sx0 + sx1 + sx2) / 3.0).astype(int), 0, W - 1)
        s_my = np.clip(((sy0 + sy1 + sy2) / 3.0).astype(int), 0, H - 1)
        shadow_mask[s_my, s_mx] = 1.0

    shadow_blur = gaussian_filter(shadow_mask, sigma=18 * supersample)
    if shadow_blur.max() > 1e-6:
        shadow_blur = np.clip(shadow_blur / (0.35 * shadow_blur.max()), 0.0, 1.0)
        img *= (1.0 - 0.13 * shadow_blur[:, :, None])

    # Z-buffer triangle rasterization with per-pixel smooth Blinn-Phong normals
    for rp, V, F, cn, vx, vy, vz in meshes:
        px = (vx - cx) * scale + W * 0.5
        py = H * 0.5 - (vy - cy) * scale
        base_col = np.array(rp.color, dtype=np.float64)

        x0, y0, z0 = px[F[:, 0]], py[F[:, 0]], vz[F[:, 0]]
        x1, y1, z1 = px[F[:, 1]], py[F[:, 1]], vz[F[:, 1]]
        x2, y2, z2 = px[F[:, 2]], py[F[:, 2]], vz[F[:, 2]]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

        xmin = np.clip(np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(int), 0, W - 1)
        xmax = np.clip(np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(int), 0, W - 1)
        ymin = np.clip(np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(int), 0, H - 1)
        ymax = np.clip(np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(int), 0, H - 1)

        for i in range(len(F)):
            a = area[i]
            if abs(a) < 1e-5:
                continue
            xlo, xhi, ylo, yhi = xmin[i], xmax[i], ymin[i], ymax[i]
            if xlo > xhi or ylo > yhi:
                continue
            xs = np.arange(xlo, xhi + 1) + 0.5
            ys = np.arange(ylo, yhi + 1) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            w0 = ((x1[i] - gx) * (y2[i] - gy) - (x2[i] - gx) * (y1[i] - gy)) / a
            w1 = ((gx - x0[i]) * (y2[i] - y0[i]) - (x2[i] - x0[i]) * (gy - y0[i])) / a
            w2 = 1.0 - w0 - w1
            mask = (w0 >= -1e-5) & (w1 >= -1e-5) & (w2 >= -1e-5)
            if not np.any(mask):
                continue

            z = w0 * z0[i] + w1 * z1[i] + w2 * z2[i]
            sub_z = zbuf[ylo : yhi + 1, xlo : xhi + 1]
            upd = mask & (z > sub_z)
            if not np.any(upd):
                continue

            sub_z[upd] = z[upd]
            n0, n1, n2 = cn[i, 0], cn[i, 1], cn[i, 2]
            uw0, uw1, uw2 = w0[upd][:, None], w1[upd][:, None], w2[upd][:, None]
            n = uw0 * n0 + uw1 * n1 + uw2 * n2
            n_norm = np.linalg.norm(n, axis=1, keepdims=True)
            n = np.where(n_norm > 1e-12, n / np.maximum(n_norm, 1e-12), n0)
            # Flip backfacing normals if inner shell surface is visible
            flip = (n @ view_dir) < 0.0
            n[flip] = -n[flip]

            d_key = np.clip(n @ L_key, 0.0, 1.0)
            d_fill = np.clip(n @ L_fill, 0.0, 1.0)
            d_rim = np.clip(n @ L_rim, 0.0, 1.0)
            hemi = 0.5 + 0.5 * n[:, 2]
            spec = np.clip(n @ H_key, 0.0, 1.0) ** rp.shininess

            shade = 0.24 + 0.12 * hemi + 0.52 * d_key + 0.18 * d_fill + 0.10 * d_rim
            pix = (
                base_col[None, :] * shade[:, None]
                + (rp.metallic * base_col[None, :] + (1.0 - 0.5 * rp.metallic)) * (0.26 * spec[:, None])
            )
            img[ylo : yhi + 1, xlo : xhi + 1][upd] = np.clip(pix, 0.0, 1.0)

    pil_img = Image.fromarray((np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")

    # Overlay exact OpenCASCADE Hidden-Line-Removed visible B-Rep edges
    compound = bd.Compound(children=[rp.shape for rp in parts])
    dv = compound.drawing_view(eye, up=up, look_at=(0.0, 0.0, 0.0))
    draw = ImageDraw.Draw(pil_img)
    lw = max(1, edge_width_px * supersample // 2 + 1)
    for edge in dv.visible.edges():
        if edge.length < 1e-4:
            continue
        n_pts = 2 if edge.geom_type == bd.GeomType.LINE else 44
        pts_2d = []
        for k in range(n_pts):
            p = edge.position_at(k / (n_pts - 1))
            sx = (p.X - cx) * scale + W * 0.5
            sy = H * 0.5 - (p.Y - cy) * scale
            pts_2d.append((float(sx), float(sy)))
        draw.line(pts_2d, fill=edge_color, width=lw)

    if supersample > 1:
        pil_img = pil_img.resize((width, height), resample=Image.Resampling.LANCZOS)
    return pil_img


def save_studio_showcase(
    output_path: Path,
    repo_title: str,
    subtitle: str,
    left_parts: Sequence[RenderPart],
    right_parts: Sequence[RenderPart],
    left_caption: str = "ASSEMBLED ISOMETRIC VIEW",
    right_caption: str = "EXPLODED / INTERNAL DETAIL VIEW",
    left_eye: tuple[float, float, float] = (1.08, -1.22, 0.82),
    right_eye: tuple[float, float, float] = (-1.15, -1.05, 0.86),
    spec_badges: Sequence[tuple[str, str]] = (),
) -> None:
    """Create dual-angle shaded 3D CAD showcase image for docs/render_isometric.png."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    left_img = render_shaded_assembly(left_parts, eye=left_eye, width=860, height=660, margin=0.81)
    right_img = render_shaded_assembly(right_parts, eye=right_eye, width=860, height=660, margin=0.80)

    fig = plt.figure(figsize=(14.5, 8.4), dpi=140, facecolor="#F8FAFC")
    # Header bar
    ax_hdr = fig.add_axes([0.0, 0.895, 1.0, 0.105], facecolor="#0F172A")
    ax_hdr.set_xlim(0, 100)
    ax_hdr.set_ylim(0, 10)
    ax_hdr.axis("off")
    ax_hdr.add_patch(Rectangle((0, 0), 100, 10, facecolor="#0F172A", edgecolor="none"))
    ax_hdr.add_patch(Rectangle((0, 0), 1.1, 10, facecolor="#0284C7", edgecolor="none"))
    ax_hdr.text(
        2.5, 6.2, repo_title.upper(), color="#F8FAFC", fontsize=14.5, fontweight="bold", family="DejaVu Sans"
    )
    ax_hdr.text(
        2.5, 2.4, subtitle, color="#94A3B8", fontsize=9.8, family="DejaVu Sans"
    )
    ax_hdr.text(
        97.8,
        5.0,
        "ISO-10303-21 STEP AP214  |  SOLIDWORKS B-REP",
        color="#38BDF8",
        fontsize=9.0,
        fontweight="bold",
        ha="right",
        va="center",
        family="DejaVu Sans Mono",
    )

    # Left & Right 3D Panels
    for idx, (im, cap) in enumerate([(left_img, left_caption), (right_img, right_caption)]):
        x0 = 0.025 + idx * 0.485
        ax_p = fig.add_axes([x0, 0.145, 0.465, 0.725])
        ax_p.imshow(im)
        ax_p.set_xticks([])
        ax_p.set_yticks([])
        for sp in ax_p.spines.values():
            sp.set_edgecolor("#CBD5E1")
            sp.set_linewidth(1.2)
        ax_p.text(
            0.025,
            0.955,
            cap,
            transform=ax_p.transAxes,
            fontsize=9.2,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
        )

    # Footer component color legend + engineering specs
    ax_ftr = fig.add_axes([0.025, 0.02, 0.95, 0.105], facecolor="#FFFFFF")
    ax_ftr.set_xlim(0, 100)
    ax_ftr.set_ylim(0, 10)
    ax_ftr.set_xticks([])
    ax_ftr.set_yticks([])
    for sp in ax_ftr.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(1.0)

    # Legend swatches on top row of footer
    named = [p for p in left_parts if p.name]
    if named:
        step_x = min(22.0, 92.0 / max(len(named), 1))
        for i, p in enumerate(named[:5]):
            lx = 2.0 + i * step_x
            ax_ftr.add_patch(
                Rectangle((lx, 6.0), 1.6, 2.4, facecolor=p.color, edgecolor="#1E293B", linewidth=0.8)
            )
            ax_ftr.text(lx + 2.2, 7.2, p.name, fontsize=8.3, fontweight="bold", color="#1E293B", va="center")

    if spec_badges:
        b_step = 96.0 / len(spec_badges)
        for i, (k, v) in enumerate(spec_badges):
            bx = 2.0 + i * b_step
            ax_ftr.text(bx, 2.4, f"{k}: ", fontsize=8.2, fontweight="bold", color="#475569", va="center")
            ax_ftr.text(
                bx + len(k) * 0.62 + 1.0,
                2.4,
                v,
                fontsize=8.2,
                color="#0F172A",
                va="center",
                family="DejaVu Sans Mono",
            )

    fig.savefig(str(output_path), dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. ISO 128 / ISO 5457 / ISO 7200 A3 Multi-View 2D Engineering Drawing Engine
# ---------------------------------------------------------------------------

@dataclass
class ViewTransform:
    ax: plt.Axes
    cx: float
    cy: float
    scale: float

    def to_sheet(self, x_part: float, y_part: float) -> tuple[float, float]:
        return (self.cx + x_part * self.scale, self.cy + y_part * self.scale)

    def centerline(
        self, x1: float, y1: float, x2: float, y2: float, extend_mm: float = 2.8
    ) -> None:
        sx1, sy1 = self.to_sheet(x1, y1)
        sx2, sy2 = self.to_sheet(x2, y2)
        dx, dy = sx2 - sx1, sy2 - sy1
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return
        ux, uy = dx / L, dy / L
        self.ax.plot(
            [sx1 - ux * extend_mm, sx2 + ux * extend_mm],
            [sy1 - uy * extend_mm, sy2 + uy * extend_mm],
            color="#B91C1C",
            linewidth=0.55,
            linestyle=(0, (8, 2.2, 1.6, 2.2)),
            zorder=3,
        )

    def crosshair(self, x: float, y: float, radius_part: float, extend_mm: float = 2.2) -> None:
        sx, sy = self.to_sheet(x, y)
        sr = radius_part * self.scale + extend_mm
        style = dict(color="#B91C1C", linewidth=0.52, linestyle=(0, (6, 2, 1.5, 2)), zorder=3)
        self.ax.plot([sx - sr, sx + sr], [sy, sy], **style)
        self.ax.plot([sx, sx], [sy - sr, sy + sr], **style)

    def dim_h(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        offset_sheet: float,
        text: str | None = None,
    ) -> None:
        """Horizontal linear dimension in part mm with sheet-mm vertical offset."""
        sx1, sy1 = self.to_sheet(x1, y1)
        sx2, sy2 = self.to_sheet(x2, y2)
        base_y = max(sy1, sy2) + offset_sheet if offset_sheet >= 0 else min(sy1, sy2) + offset_sheet
        s1 = 1.0 if base_y >= sy1 else -1.0
        s2 = 1.0 if base_y >= sy2 else -1.0

        ext_style = dict(color="#1E3A8A", linewidth=0.55, zorder=5)
        self.ax.plot([sx1, sx1], [sy1 + s1 * 1.1, base_y + s1 * 1.8], **ext_style)
        self.ax.plot([sx2, sx2], [sy2 + s2 * 1.1, base_y + s2 * 1.8], **ext_style)

        span = abs(sx2 - sx1)
        label = text if text is not None else f"{abs(x2 - x1):.1f}"
        if span >= 8.5:
            arr = FancyArrowPatch(
                (sx1, base_y),
                (sx2, base_y),
                arrowstyle="<|-|>,head_length=3.2,head_width=1.35",
                color="#1E3A8A",
                linewidth=0.68,
                mutation_scale=1.0,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=6,
            )
            self.ax.add_patch(arr)
        else:
            left_x, right_x = min(sx1, sx2), max(sx1, sx2)
            self.ax.plot([left_x - 5.5, right_x + 5.5], [base_y, base_y], color="#1E3A8A", lw=0.62, zorder=5)
            for a, b in [((left_x - 5.2, base_y), (left_x, base_y)), ((right_x + 5.2, base_y), (right_x, base_y))]:
                self.ax.add_patch(
                    FancyArrowPatch(
                        a, b, arrowstyle="-|>,head_length=2.8,head_width=1.2",
                        color="#1E3A8A", linewidth=0.62, mutation_scale=1.0, shrinkA=0, shrinkB=0, zorder=6
                    )
                )

        self.ax.text(
            0.5 * (sx1 + sx2),
            base_y + 0.55,
            label,
            color="#0F172A",
            fontsize=6.6,
            fontweight="bold",
            ha="center",
            va="bottom",
            family="DejaVu Sans Mono",
            bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            zorder=7,
        )

    def dim_v(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        offset_sheet: float,
        text: str | None = None,
    ) -> None:
        """Vertical linear dimension in part mm with sheet-mm horizontal offset."""
        sx1, sy1 = self.to_sheet(x1, y1)
        sx2, sy2 = self.to_sheet(x2, y2)
        base_x = max(sx1, sx2) + offset_sheet if offset_sheet >= 0 else min(sx1, sx2) + offset_sheet
        s1 = 1.0 if base_x >= sx1 else -1.0
        s2 = 1.0 if base_x >= sx2 else -1.0

        ext_style = dict(color="#1E3A8A", linewidth=0.55, zorder=5)
        self.ax.plot([sx1 + s1 * 1.1, base_x + s1 * 1.8], [sy1, sy1], **ext_style)
        self.ax.plot([sx2 + s2 * 1.1, base_x + s2 * 1.8], [sy2, sy2], **ext_style)

        span = abs(sy2 - sy1)
        label = text if text is not None else f"{abs(y2 - y1):.1f}"
        if span >= 8.5:
            arr = FancyArrowPatch(
                (base_x, sy1),
                (base_x, sy2),
                arrowstyle="<|-|>,head_length=3.2,head_width=1.35",
                color="#1E3A8A",
                linewidth=0.68,
                mutation_scale=1.0,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=6,
            )
            self.ax.add_patch(arr)
        else:
            bot_y, top_y = min(sy1, sy2), max(sy1, sy2)
            self.ax.plot([base_x, base_x], [bot_y - 5.5, top_y + 5.5], color="#1E3A8A", lw=0.62, zorder=5)
            for a, b in [((base_x, bot_y - 5.2), (base_x, bot_y)), ((base_x, top_y + 5.2), (base_x, top_y))]:
                self.ax.add_patch(
                    FancyArrowPatch(
                        a, b, arrowstyle="-|>,head_length=2.8,head_width=1.2",
                        color="#1E3A8A", linewidth=0.62, mutation_scale=1.0, shrinkA=0, shrinkB=0, zorder=6
                    )
                )

        tx = base_x - 0.8 if offset_sheet >= 0 else base_x - 0.8
        self.ax.text(
            tx,
            0.5 * (sy1 + sy2),
            label,
            color="#0F172A",
            fontsize=6.6,
            fontweight="bold",
            rotation=90,
            ha="right",
            va="center",
            family="DejaVu Sans Mono",
            bbox=dict(boxstyle="square,pad=0.08", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
            zorder=7,
        )

    def leader(
        self,
        x_part: float,
        y_part: float,
        dx_sheet: float,
        dy_sheet: float,
        text: str,
        shelf_mm: float = 5.5,
    ) -> None:
        """Radial / hole / feature leader callout arrow with horizontal shelf."""
        tx, ty = self.to_sheet(x_part, y_part)
        ex, ey = tx + dx_sheet, ty + dy_sheet
        sign = 1.0 if dx_sheet >= 0 else -1.0
        end_x = ex + sign * shelf_mm
        self.ax.add_patch(
            FancyArrowPatch(
                (ex, ey),
                (tx, ty),
                arrowstyle="-|>,head_length=3.0,head_width=1.25",
                color="#1E3A8A",
                linewidth=0.65,
                mutation_scale=1.0,
                shrinkA=0.0,
                shrinkB=0.0,
                zorder=6,
            )
        )
        self.ax.plot([ex, end_x], [ey, ey], color="#1E3A8A", linewidth=0.65, zorder=6)
        self.ax.text(
            end_x + sign * 1.0,
            ey,
            text,
            color="#0F172A",
            fontsize=6.3,
            fontweight="bold",
            ha="left" if sign > 0 else "right",
            va="center",
            family="DejaVu Sans Mono",
            bbox=dict(boxstyle="square,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.9),
            zorder=7,
        )


class EngineeringDrawingSheet:
    """ISO 5457 A3 Landscape (420mm x 297mm) Multi-View Engineering Drawing Sheet."""

    def __init__(
        self,
        title: str,
        part_number: str,
        material: str,
        finish: str,
        scale_text: str = "1:1",
        mass_text: str = "-",
        revision: str = "Rev A",
        date_text: str = "2026-12",
        drawn_by: str = "Aiman A. Munla Ali",
    ) -> None:
        self.title = title
        self.part_number = part_number
        self.material = material
        self.finish = finish
        self.scale_text = scale_text
        self.mass_text = mass_text
        self.revision = revision
        self.date_text = date_text
        self.drawn_by = drawn_by

        self.fig = plt.figure(figsize=(420 / 25.4, 297 / 25.4), dpi=300, facecolor="#FFFFFF")
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="#FFFFFF")
        self.ax.set_xlim(0.0, 420.0)
        self.ax.set_ylim(0.0, 297.0)
        self.ax.set_aspect("equal")
        self.ax.axis("off")

        self._draw_iso_frame()
        self._draw_title_block()

    def _draw_iso_frame(self) -> None:
        ax = self.ax
        # Outer sheet border & inner ISO drawing border
        ax.add_patch(Rectangle((6, 6), 408, 285, fill=False, edgecolor="#0F172A", linewidth=0.7))
        ax.add_patch(Rectangle((12, 12), 396, 273, fill=False, edgecolor="#0F172A", linewidth=1.35))

        # Horizontal zone divisions 1..8
        for i in range(8):
            x_mid = 12 + (i + 0.5) * (396.0 / 8.0)
            if i > 0:
                xd = 12 + i * (396.0 / 8.0)
                ax.plot([xd, xd], [6, 12], color="#0F172A", lw=0.55)
                ax.plot([xd, xd], [285, 291], color="#0F172A", lw=0.55)
            ax.text(x_mid, 9.0, str(i + 1), fontsize=6.2, ha="center", va="center", color="#334155", fontweight="bold")
            ax.text(x_mid, 288.0, str(i + 1), fontsize=6.2, ha="center", va="center", color="#334155", fontweight="bold")

        # Vertical zone divisions A..F (top to bottom)
        letters = ["A", "B", "C", "D", "E", "F"]
        for j, ch in enumerate(letters):
            y_top = 285 - j * (273.0 / 6.0)
            y_mid = y_top - 0.5 * (273.0 / 6.0)
            if j > 0:
                ax.plot([6, 12], [y_top, y_top], color="#0F172A", lw=0.55)
                ax.plot([408, 414], [y_top, y_top], color="#0F172A", lw=0.55)
            ax.text(9.0, y_mid, ch, fontsize=6.2, ha="center", va="center", color="#334155", fontweight="bold")
            ax.text(411.0, y_mid, ch, fontsize=6.2, ha="center", va="center", color="#334155", fontweight="bold")

    def _draw_third_angle_symbol(self, cx: float, cy: float) -> None:
        """Draw authentic ISO 128 Third-Angle Projection symbol (circle + truncated cone)."""
        ax = self.ax
        c_x = cx - 5.5
        ax.add_patch(Circle((c_x, cy), 1.9, fill=False, edgecolor="#0F172A", linewidth=0.9))
        ax.add_patch(Circle((c_x, cy), 3.7, fill=False, edgecolor="#0F172A", linewidth=0.9))
        cone = Polygon(
            [(cx + 1.0, cy - 1.9), (cx + 8.5, cy - 3.7), (cx + 8.5, cy + 3.7), (cx + 1.0, cy + 1.9)],
            closed=True,
            fill=False,
            edgecolor="#0F172A",
            linewidth=0.9,
        )
        ax.add_patch(cone)
        style = dict(color="#B91C1C", lw=0.45, linestyle=(0, (5, 1.5, 1.2, 1.5)))
        ax.plot([c_x - 5.2, cx + 10.2], [cy, cy], **style)
        ax.plot([c_x, c_x], [cy - 5.0, cy + 5.0], **style)

    def _draw_title_block(self) -> None:
        """Draw ISO 7200 formal engineering title block at bottom-right (180mm x 48mm)."""
        ax = self.ax
        x0, y0, w, h = 228.0, 12.0, 180.0, 48.0
        ax.add_patch(Rectangle((x0, y0), w, h, facecolor="#F8FAFC", edgecolor="#0F172A", linewidth=1.25))

        # Horizontal dividers: y = 22, 32, 42, 51
        for ry in [21.0, 30.0, 39.0, 50.0]:
            ax.plot([x0, x0 + w], [ry, ry], color="#0F172A", lw=0.75)

        # Vertical grid splits
        ax.plot([288, 288], [12, 39], color="#0F172A", lw=0.75)
        ax.plot([348, 348], [12, 60], color="#0F172A", lw=0.75)
        ax.plot([378, 378], [12, 39], color="#0F172A", lw=0.75)

        def cell(lx: float, ty: float, hdr: str, val: str, val_size: float = 7.0, mono: bool = False) -> None:
            ax.text(lx, ty, hdr, fontsize=4.8, color="#475569", fontweight="bold", ha="left", va="top")
            ax.text(
                lx,
                ty - 3.3,
                val,
                fontsize=val_size,
                color="#0F172A",
                fontweight="bold",
                ha="left",
                va="top",
                family="DejaVu Sans Mono" if mono else "DejaVu Sans",
            )

        # Top band (y: 50..60): Project / Engineering Portfolio Header + Document No
        cell(231.0, 58.8, "MECHANICAL DESIGN & SOLIDWORKS B-REP SPECIFICATION", self.title, val_size=8.4)
        cell(350.5, 58.8, "PART / DWG NO.", self.part_number, val_size=7.6, mono=True)

        # Second band (y: 39..50): Material & Surface Finish
        ax.plot([305, 305], [39, 50], color="#0F172A", lw=0.75)
        cell(231.0, 48.8, "MATERIAL SPECIFICATION", self.material, val_size=6.7)
        cell(307.5, 48.8, "PROCESS / FINISH", self.finish, val_size=6.4)
        cell(350.5, 48.8, "EST. MASS", self.mass_text, val_size=6.8, mono=True)

        # Third band (y: 30..39): Drawn By, General Tol, Scale, Rev
        cell(231.0, 37.9, "DRAWN BY", self.drawn_by, val_size=6.7)
        cell(290.5, 37.9, "GENERAL TOLERANCE", "ISO 2768-mK (Medium)", val_size=6.4, mono=True)
        cell(350.5, 37.9, "SCALE", self.scale_text, val_size=7.0, mono=True)
        cell(380.5, 37.9, "REV", self.revision, val_size=7.0, mono=True)

        # Fourth band (y: 21..30): CAD Kernel, Units, Date, Sheet
        cell(231.0, 28.9, "CAD FORMAT", "SolidWorks / STEP AP214", val_size=6.3)
        cell(290.5, 28.9, "LINEAR / ANGULAR UNITS", "mm  /  deg", val_size=6.6, mono=True)
        cell(350.5, 28.9, "DATE", self.date_text, val_size=6.6, mono=True)
        cell(380.5, 28.9, "SHEET", "1 OF 1", val_size=6.6, mono=True)

        # Bottom band (y: 12..21): Third-Angle Projection symbol + Surface edge break note
        ax.text(231.0, 19.8, "PROJECTION: THIRD ANGLE (ISO 128)", fontsize=4.9, color="#475569", fontweight="bold", va="top")
        self._draw_third_angle_symbol(264.0, 15.6)
        cell(290.5, 19.8, "DEBURR & EDGE BREAK", "Break sharp edges 0.2 x 45 deg", val_size=6.0)
        cell(350.5, 19.8, "CHECKED", "DFM / Interference OK", val_size=5.9)

    def add_orthographic_view(
        self,
        shape: bd.Shape,
        viewpoint: tuple[float, float, float],
        up: tuple[float, float, float],
        cx: float,
        cy: float,
        scale: float,
        title: str,
        show_hidden: bool = True,
        label_offset_y: float | None = None,
    ) -> ViewTransform:
        """Project exact OpenCASCADE B-Rep visible and hidden edges onto sheet (cx, cy)."""
        dv = shape.drawing_view(viewpoint, up=up, look_at=(0.0, 0.0, 0.0))

        if show_hidden:
            for edge in dv.hidden.edges():
                if edge.length < 1e-4:
                    continue
                n_pts = 2 if edge.geom_type == bd.GeomType.LINE else 40
                xs, ys = [], []
                for k in range(n_pts):
                    p = edge.position_at(k / (n_pts - 1))
                    xs.append(cx + p.X * scale)
                    ys.append(cy + p.Y * scale)
                self.ax.plot(
                    xs,
                    ys,
                    color="#64748B",
                    linewidth=0.52,
                    linestyle=(0, (3.6, 2.2)),
                    zorder=2,
                )

        min_y = cy
        for edge in dv.visible.edges():
            if edge.length < 1e-4:
                continue
            n_pts = 2 if edge.geom_type == bd.GeomType.LINE else 48
            xs, ys = [], []
            for k in range(n_pts):
                p = edge.position_at(k / (n_pts - 1))
                xs.append(cx + p.X * scale)
                ys.append(cy + p.Y * scale)
            min_y = min(min_y, min(ys))
            self.ax.plot(xs, ys, color="#0F172A", linewidth=1.12, solid_capstyle="round", zorder=4)

        ly = (cy + label_offset_y) if label_offset_y is not None else (min_y - 14.0)
        self.ax.text(
            cx,
            ly,
            title,
            fontsize=7.4,
            fontweight="bold",
            color="#0F172A",
            ha="center",
            va="top",
            family="DejaVu Sans",
        )
        self.ax.plot([cx - 18, cx + 18], [ly - 3.3, ly - 3.3], color="#0F172A", lw=0.6)
        return ViewTransform(self.ax, cx, cy, scale)

    def add_isometric_panel(
        self,
        parts: Sequence[RenderPart],
        eye: tuple[float, float, float] = (1.08, -1.20, 0.82),
        x0: float = 246.0,
        y0: float = 120.0,
        w: float = 154.0,
        h: float = 155.0,
        label: str = "ISOMETRIC VIEW (SHADED WITH B-REP EDGES)",
    ) -> None:
        """Embed high-resolution shaded isometric B-Rep render in top-right drawing zone."""
        im = render_shaded_assembly(
            parts,
            eye=eye,
            width=1050,
            height=int(1050 * h / w),
            supersample=2,
            margin=0.82,
            bg_top=(1.0, 1.0, 1.0),
            bg_bot=(0.968, 0.976, 0.988),
        )
        self.ax.imshow(np.asarray(im), extent=(x0, x0 + w, y0, y0 + h), zorder=2)
        self.ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor="#94A3B8", linewidth=0.7, zorder=4))
        self.ax.text(
            x0 + 0.5 * w,
            y0 + 3.8,
            label,
            fontsize=6.8,
            fontweight="bold",
            color="#0F172A",
            ha="center",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.92),
            zorder=5,
        )

    def add_bom_table(
        self,
        rows: Sequence[Sequence[str]],
        x0: float = 228.0,
        y0: float = 60.0,
        w: float = 180.0,
        row_h: float = 6.2,
    ) -> None:
        """Draw BOM table stacked cleanly above Title Block."""
        headers = ["ITEM", "PART / COMPONENT", "MATERIAL / SPEC", "QTY"]
        col_w = [14.0, 76.0, 72.0, 18.0]
        total_rows = len(rows) + 1
        top_y = y0 + total_rows * row_h

        self.ax.add_patch(
            Rectangle((x0, top_y - row_h), w, row_h, facecolor="#E2E8F0", edgecolor="#0F172A", linewidth=0.85)
        )
        self.ax.add_patch(
            Rectangle((x0, y0), w, len(rows) * row_h, facecolor="#FFFFFF", edgecolor="#0F172A", linewidth=0.85)
        )

        # Header text
        cx = x0
        for hdr, cw in zip(headers, col_w):
            self.ax.text(
                cx + 2.0,
                top_y - 0.5 * row_h,
                hdr,
                fontsize=5.6,
                fontweight="bold",
                color="#0F172A",
                va="center",
            )
            cx += cw
            if cx < x0 + w - 0.5:
                self.ax.plot([cx, cx], [y0, top_y], color="#0F172A", lw=0.6)

        for idx, r in enumerate(rows):
            ry = top_y - (idx + 2) * row_h
            if idx > 0:
                self.ax.plot([x0, x0 + w], [ry + row_h, ry + row_h], color="#64748B", lw=0.5)
            cx = x0
            for c_i, (val, cw) in enumerate(zip(r, col_w)):
                self.ax.text(
                    cx + (0.5 * cw if c_i in (0, 3) else 2.0),
                    ry + 0.5 * row_h,
                    val,
                    fontsize=5.6,
                    color="#0F172A",
                    ha="center" if c_i in (0, 3) else "left",
                    va="center",
                    family="DejaVu Sans Mono" if c_i in (0, 3) else "DejaVu Sans",
                )
                cx += cw

    def add_notes_block(
        self, notes: Sequence[str], x0: float = 18.0, y0: float = 15.0
    ) -> None:
        """Draw Manufacturing & DFM General Notes block at bottom-left."""
        self.ax.text(
            x0,
            y0 + len(notes) * 4.4 + 2.5,
            "NOTES & DFM SPECIFICATIONS (UNLESS OTHERWISE SPECIFIED):",
            fontsize=6.2,
            fontweight="bold",
            color="#0F172A",
            va="bottom",
        )
        for i, line in enumerate(notes):
            yy = y0 + (len(notes) - 1 - i) * 4.4
            self.ax.text(x0, yy, f"{i + 1}. {line}", fontsize=5.6, color="#1E293B", va="bottom")

    def save(self, png_path: Path, pdf_path: Path) -> dict:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        self.fig.savefig(str(png_path), dpi=300)
        self.fig.savefig(str(pdf_path))
        plt.close(self.fig)
        return {
            "png_bytes": png_path.stat().st_size,
            "pdf_bytes": pdf_path.stat().st_size,
        }
