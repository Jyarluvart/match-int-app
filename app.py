# -*- coding: utf-8 -*-
"""MATCH - mobile demo for judges.

Flow: take a photo of the damaged wall -> tap the damage -> tap one intact brick
-> MATCH estimates the missing bricks, ranks repair materials and renders the repair.

SAM runs in *point-prompt* mode (one image embedding + a few taps) instead of
automatic "segment everything" mode, so it fits a 2-CPU / ~2.7 GB cloud server.
"""

import hashlib
import io
import os
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

try:  # iPhone photos may arrive as HEIC
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:
    pass

st.set_page_config(page_title="MATCH | Material Compatibility Platform", page_icon="🧱", layout="wide")

import cv2  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402
from streamlit_image_coordinates import streamlit_image_coordinates  # noqa: E402

import match_core as core
import export_cad  # noqa: E402
import importlib  # noqa: E402
import law_check  # noqa: E402
import adaptive  # noqa: E402

# Streamlit Cloud keeps imported modules between redeploys; make sure helper modules match this app.py
adaptive = importlib.reload(adaptive)
law_check = importlib.reload(law_check)

torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))



APP_DIR = Path(__file__).resolve().parent
# SAM 2.1 (Meta, Sept 2024) - Hiera-Tiny image predictor
SAM_NAME = "SAM 2.1 Hiera-T"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"
CKPT_PATH = APP_DIR / "weights" / "sam2.1_hiera_tiny.pt"
CKPT_BYTES = 156_008_466
CKPT_URLS = [
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
]
MAX_SIDE = 1024           # every photo is resized to this before analysis
REF_W_MM, REF_H_MM = 200, 50  # reference unit size; overwritten by the sidebar (brick 200x50, tile 100x100)
WALL_TYPE = "brick"

DAMAGE_COLOR = np.array([235, 64, 52], dtype=np.float32)
BRICK_COLOR = np.array([40, 110, 245], dtype=np.float32)


# ---------------------------------------------------------------- resources
@st.cache_resource(show_spinner=False)
def model_lock():
    # One SAM encoder run at a time: protects RAM when several judges press at once.
    return threading.Lock()


def ensure_checkpoint():
    if CKPT_PATH.exists() and CKPT_PATH.stat().st_size == CKPT_BYTES:
        return CKPT_PATH
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CKPT_PATH.with_suffix(".part")
    errors = []
    for url in CKPT_URLS:
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            if tmp.stat().st_size == CKPT_BYTES:
                tmp.replace(CKPT_PATH)
                return CKPT_PATH
            errors.append(f"{url}: incomplete download")
        except Exception as err:  # try the next source
            errors.append(f"{url}: {err}")
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download("facebook/sam2.1-hiera-tiny", "sam2.1_hiera_tiny.pt")
        return Path(path)
    except Exception as err:
        errors.append(f"huggingface: {err}")
    raise RuntimeError("Could not download the SAM checkpoint:\n" + "\n".join(errors))


@st.cache_resource(show_spinner=False)
def load_sam():
    ckpt = ensure_checkpoint()
    model = build_sam2(SAM_CONFIG, str(ckpt), device="cpu")
    model.eval()
    return model


@st.cache_data(show_spinner=False)
def load_base_materials():
    return core.load_materials_table(core.DEFAULT_MATERIALS_CSV, core.DEFAULT_TEXTURE_DIR)


def load_materials():
    """Built-in catalog + materials the user added, limited to the chosen wall type.

    Brick walls only get brick-repair materials (brick units and mortar patches); tile walls only get tiles."""
    import pandas as pd

    base = load_base_materials()
    extra = st.session_state.get("custom_materials", [])
    df = pd.concat([base, pd.DataFrame(extra)], ignore_index=True) if extra else base
    if "wall_type" in df.columns:
        df = df[df["wall_type"].fillna(WALL_TYPE) == WALL_TYPE].reset_index(drop=True)
    return df


# ---------------------------------------------------------------- helpers
def prepare_image(raw_bytes):
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    pil.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return np.array(pil)


def compute_embedding(img):
    """Run the SAM 2.1 image encoder once per photo; taps only run the light mask decoder."""
    model = load_sam()
    with model_lock():
        predictor = SAM2ImagePredictor(model)
        with torch.inference_mode():
            predictor.set_image(img)
        return {"features": predictor._features, "orig_hw": predictor._orig_hw}


def predictor_from_embedding(emb):
    predictor = SAM2ImagePredictor(load_sam())
    predictor._features = emb["features"]
    predictor._orig_hw = emb["orig_hw"]
    predictor._is_image_set = True
    predictor._is_batch = False
    return predictor


def predict_masks(emb, points):
    predictor = predictor_from_embedding(emb)
    coords = np.array(points, dtype=np.float32)
    labels = np.ones(len(points), dtype=np.int32)
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels, multimask_output=True)
    return [((m > 0).astype(np.uint8) * 255) for m in masks], [float(s) for s in scores]


def predict_brick(emb, pt, img_shape):
    """Ordered brick masks for one tap. Normal case: SAM's point masks in the usual order.
    Fallback, only when that pick covers >3% of the photo (far wall, tiny bricks): add point+box
    prompts at brick scales and rank all masks by brick shape, size and how fully they fill their box."""
    masks, scores = predict_masks(emb, [pt])
    order = order_brick(masks, scores)
    if float((masks[order[0]] > 0).mean()) <= 0.03:
        return [masks[i] for i in order]
    predictor = predictor_from_embedding(emb)
    H, W = img_shape[:2]
    ratio = REF_W_MM / REF_H_MM
    for frac in (0.03, 0.05, 0.08, 0.12):
        bw = W * frac
        bh = bw / ratio
        box = np.array([pt[0] - bw / 2, pt[1] - bh / 2, pt[0] + bw / 2, pt[1] + bh / 2], dtype=np.float32)
        try:
            with torch.inference_mode():
                m, sc, _ = predictor.predict(point_coords=np.array([pt], np.float32), point_labels=np.ones(1, np.int32),
                                             box=box, multimask_output=False)
            masks.append((m[0] > 0).astype(np.uint8) * 255)
            scores.append(float(sc[0]))
        except Exception:
            pass
    total = float(masks[0].size)
    best = max(scores)
    target = REF_W_MM / REF_H_MM

    def cost(i):
        box = bbox_of(masks[i])
        if box is None:
            return 1e9
        w, h = box[2] - box[0] + 1, box[3] - box[1] + 1
        area = float((masks[i] > 0).sum())
        return (abs(np.log(max(w, 1) / max(h, 1) / target)) + (0.0 if scores[i] >= 0.6 * best else 2.0)
                + (3.0 if area / total > 0.03 else 0.0) + (1.0 - min(1.0, area / float(w * h))))

    return [masks[i] for i in sorted(range(len(masks)), key=cost)]


def bbox_of(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max(), ys.max()


def order_damage(masks, scores):
    """Pick a damaged patch, not a fragment and not the whole wall.

    Among masks covering 1-30% of the photo, take the most confident one; if SAM is unsure
    about all of them (score < 0.3), take the largest of those instead."""
    total = masks[0].size
    areas = [float((m > 0).sum()) / total for m in masks]
    cand = [i for i in range(len(masks)) if 0.01 <= areas[i] <= 0.30]
    if not cand:
        return sorted(range(len(masks)), key=lambda i: scores[i], reverse=True)
    if max(scores[i] for i in cand) >= 0.3:
        first = max(cand, key=lambda i: scores[i])
    else:
        first = max(cand, key=lambda i: areas[i])
    rest = sorted((i for i in range(len(masks)) if i != first), key=lambda i: scores[i], reverse=True)
    return [first] + rest


def order_brick(masks, scores):
    """Prefer a confident mask shaped like a brick (about 4:1)."""
    best = max(scores)
    target = REF_W_MM / REF_H_MM

    def cost(i):
        box = bbox_of(masks[i])
        if box is None:
            return 1e9
        w, h = box[2] - box[0] + 1, box[3] - box[1] + 1
        ratio_err = abs(np.log(max(w, 1) / max(h, 1) / target))
        penalty = 0.0 if scores[i] >= 0.75 * best else 2.0
        return ratio_err + penalty

    return sorted(range(len(masks)), key=cost)


def suggest_damage(emb, img, n=3, grid=(8, 6), jitter=0.0, batch=12):
    """Damage proposals with no taps. SAM 2.1 decodes a grid of point prompts (automatic-mask style);
    each mask is ranked by how different it looks from the rest of the wall (Lab colour + texture),
    how solid it is, its size and SAM's confidence. The user confirms, cycles, re-detects or taps instead."""
    predictor = predictor_from_embedding(emb)
    H, W = img.shape[:2]
    gx, gy = grid
    xs = (np.arange(gx) + 0.5 + jitter) / gx * W
    ys = (np.arange(gy) + 0.5 + jitter) / gy * H
    pts = np.array([(x % W, y % H) for y in ys for x in xs], np.float32)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    tex = cv2.blur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (15, 15))
    scored = []
    with model_lock():
        for i in range(0, len(pts), batch):
            p = pts[i:i + batch]
            with torch.inference_mode():
                m, sc, _ = predictor.predict(point_coords=p[:, None, :], point_labels=np.ones((len(p), 1), np.int32),
                                             multimask_output=True)
            m, sc = np.asarray(m), np.asarray(sc)
            if m.ndim == 3:
                m, sc = m[None], sc[None]
            for j in range(m.shape[0]):
                for k in range(m.shape[1]):
                    mk = m[j, k] > 0
                    a = float(mk.mean())
                    if not (0.004 <= a <= 0.30) or sc[j, k] < 0.5:
                        continue
                    inv = ~mk
                    d_col = float(np.linalg.norm(lab[mk].mean(0) - lab[inv].mean(0)))
                    d_tex = float(abs(tex[mk].mean() - tex[inv].mean()) / (tex.mean() + 1e-6))
                    yy, xx = np.where(mk)
                    border = int(xx.min() <= 2) + int(yy.min() <= 2) + int(xx.max() >= W - 3) + int(yy.max() >= H - 3)
                    cnt, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    hull = sum(cv2.contourArea(cv2.convexHull(c)) for c in cnt) + 1.0
                    solid = float(mk.sum()) / hull
                    score = (d_col / 25 + d_tex) * float(sc[j, k]) * (a ** 0.35) * (0.5 + solid) * (0.45 ** border)
                    scored.append((score, mk))
    scored.sort(key=lambda x: -x[0])
    out = []
    for _, mk in scored:
        if all((mk & o).sum() / max(1, (mk | o).sum()) < 0.5 for o in out):
            out.append(mk)
        if len(out) >= n:
            break
    return [(o.astype(np.uint8) * 255) for o in out]


def mask_center(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    i = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))   # a pixel inside the mask
    return float(xs[i]), float(ys[i])


def draw_overlay(img, damage_mask, brick_mask, damage_pts, brick_pts):
    out = img.astype(np.float32)
    for mask, color in ((damage_mask, DAMAGE_COLOR), (brick_mask, BRICK_COLOR)):
        if mask is not None:
            m = mask > 0
            out[m] = out[m] * 0.5 + color * 0.5
    out = out.astype(np.uint8)
    for mask, color in ((damage_mask, (235, 64, 52)), (brick_mask, (40, 110, 245))):
        if mask is not None:
            contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, contours, -1, color, 3)
    r = max(6, img.shape[1] // 90)
    for pts, color in ((damage_pts, (235, 64, 52)), (brick_pts, (40, 110, 245))):
        for x, y in pts:
            cv2.circle(out, (int(x), int(y)), r + 3, (255, 255, 255), -1)
            cv2.circle(out, (int(x), int(y)), r, color, -1)
    return out


def reset_taps():
    for key in ("damage_pts", "brick_pts", "damage_opts", "brick_opts", "damage_auto", "sug_round"):
        st.session_state.pop(key, None)
    st.session_state["damage_choice"] = 0
    st.session_state["brick_choice"] = 0
    st.session_state["last_click"] = None


GRID_MODES = [
    "Auto per material pattern", "Use repair brick rhythm", "Running bond", "Stack bond",
    "English bond", "Flemish bond", "Common bond", "Irregular row rhythm",
    "Aligned tile grid", "Continuous no gap", "Same size with original mortar gap",
]
VIS_STYLES = {"ตารางจำนวน + infill (Quantity grid)": "Quantity grid drawing",
              "ภาพจำลองซ่อมเนียน (Smooth repair)": "Smooth repair scenario"}
TEXTURE_SOURCES = ["Material library texture", "Auto per material", "Reference brick bbox crop",
                   "Library texture + context color match"]
BLEND_MODES = ["Feather only", "Feather + color match", "Hard edge"]
LINE_COLORS = {"black": (25, 25, 25), "blue": (0, 90, 255), "white": (245, 245, 245)}


def run_estimate(img, damage_mask, brick_mask, est):
    masks = [damage_mask, brick_mask]
    fig, summary, grid = core.estimate_offset_bricks(
        img, masks, 0, 1, est["threshold"], est["mortar_x"], est["mortar_y"],
        est["offset_x"], est["offset_y"], est["bond"], None, None,
    )
    return fig, summary, grid


def run_ranking(s):
    """Order alternatives by measured geometry only (size and course-rhythm fit to the reference brick).

    The workbench score also mixes hand-set conservation / reversibility / visual priors; those have no
    measured evidence behind them yet, so the demo leaves them out."""
    mats = load_materials()
    ranking = core.compute_material_ranking(
        mats, int(s["brick_width_px"]), int(s["brick_height_px"]), REF_W_MM, REF_H_MM,
    )
    mode_of = dict(zip(mats["material_key"], mats["mode"].fillna("")))
    ranking["mode"] = ranking["material_key"].map(mode_of).fillna("texture_tile")
    ranking["compatibility_score"] = np.sqrt(ranking["scale_fit"].clip(lower=0) * ranking["rhythm_fit"].clip(lower=0)).round(3)
    ranking = ranking.sort_values("compatibility_score", ascending=False).reset_index(drop=True)
    ranking["rank"] = np.arange(1, len(ranking) + 1)
    return ranking


CUT_TO_COURSE = {"aac_block", "concrete_block"}  # large blocks are cut down to the existing brick courses


def render_repair(img, damage_mask, brick_mask, grid, row, vis=None):
    vis = vis or {}
    if str(row.get("material_key", "")) in CUT_TO_COURSE and vis.get("layout", "Auto per material pattern").startswith("Auto"):
        vis = {**vis, "layout": "Use repair brick rhythm"}
    preview, schedule, layout, _, _ = core.material_preview_for_row(
        img, [damage_mask, brick_mask], 1, damage_mask, grid, row,
        vis.get("layout", "Auto per material pattern"),
        vis.get("texture", "Material library texture"),
        vis.get("blend", "Feather only"),
        vis.get("style", "Quantity grid drawing"),
        vis.get("full_threshold", 0.95),
        vis.get("show_grid", True),
        LINE_COLORS[vis.get("line", "black")],
        vis.get("feather", 9),
        vis.get("boundary", False),
    )
    return preview, schedule, layout


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(np.asarray(arr).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- BOQ (Thai reference prices)
PRICE_NOTE = (
    "ราคาวัสดุ: สนค. กระทรวงพาณิชย์ เฉลี่ยทั้งประเทศ ส.ค. 2569 (ไม่รวม VAT) · "
    "ค่าแรง: บัญชีค่าแรงงาน กรมบัญชีกลาง ว 480 (26 มิ.ย. 2569)"
)
BRICK_PRICE = 1.89          # อิฐมอญ 7x16x3.5 ซม. บาท/ก้อน (สนค. เฉลี่ยทั้งประเทศ ส.ค. 2569)
CEMENT_BAG_PRICE = 154.46   # ปูนซีเมนต์ผสม งานก่อ ฉาบ เท มอก.80 50 กก. (3,089.29 บาท/ตัน / 20)
MORTAR_BAGS_PER_M2 = 0.20   # assumption, editable
AAC_MORTAR_BAGS_M2 = 0.40  # thin-bed mortar for AAC (assumption, editable in code)
LIME_BAG_PRICE = round(209 / 1.07, 2)   # ปูนขาว เขาขาว 25 กก. HomePro ฿209 (29 พ.ย. 69), ไม่รวม VAT
SAND_BAG_PRICE = round(36 / 1.07, 2)    # ทรายละเอียด ONGROUND 10 กก. HomePro ฿36 (29 พ.ย. 69), ไม่รวม VAT
PATCH_THICK_M = 0.02                    # patch repair thickness 2 cm (assumption, editable in code)
# Mortar patch mixes by volume, per m3 of patch: (cement kg, lime kg, sand kg, clay m3)
# 1:3 binder:sand; earthen 2 clay : 3 sand : 1 lime. Bulk densities: cement 1440, lime 560, sand 1500 kg/m3.
PATCH_MIX = {
    "cement_mortar": (0.25 * 1440, 0.0, 0.75 * 1500, 0.0, "ปูนซีเมนต์:ทราย 1:3"),
    "lime_mortar": (0.0, 0.25 * 560, 0.75 * 1500, 0.0, "ปูนขาว:ทราย 1:3"),
    "earthen_mortar": (0.0, (1 / 6) * 560, 0.5 * 1500, 1 / 3, "ดินเหนียว:ทราย:ปูนขาว 2:3:1"),
}
LABOUR = {  # material_key or category -> (บาท/ตร.ม., รายการค่าแรง)
    "masonry": (124, "ก่ออิฐมอญ ชักร่อง แต่งแนวหน้าเดียว"),
    "aac": (73, "ก่ออิฐมวลเบา ขนาด 0.20x0.60x0.075 ม."),
    "block": (93, "ก่อคอนกรีตบล๊อก ขนาด 0.19x0.39x0.07 ม."),
    "glass_block": (234, "ก่อบล็อคแก้ว 8\"x8\" เซาะร่องโชว์แนว"),
    "small_tile": (206, "บุกระเบื้องเซรามิก 4\"x4\"–6\"x6\""),
    "tile": (184, "บุกระเบื้องเซรามิก 12\"x24\" ขึ้นไป"),
    "porcelain": (196, "บุกระเบื้องแกรนิตโต้ 12\"x24\" ขึ้นไป"),
    "plaster": (109, "ฉาบปูนผนังภายนอก"),
}


def labour_for(row):
    key = str(row.get("material_key", ""))
    cat = str(row.get("category", ""))
    w = float(row.get("width_mm", 0) or 0)
    if key in {"original_brick_reference", "thai_clay_brick"} or cat == "original_material_repair":
        return LABOUR["masonry"]
    if key == "glass_block":
        return LABOUR["glass_block"]
    if key == "aac_block":
        return LABOUR["aac"]
    if key == "concrete_block":
        return LABOUR["block"]
    if key in {"lime_mortar", "cement_mortar", "earthen_mortar"} or str(row.get("mode", "")) == "procedural_fill":
        return LABOUR["plaster"]
    if "porcelain" in key:
        return LABOUR["porcelain"]
    if cat in {"tile", "contemporary_infill"}:
        return LABOUR["small_tile"] if 0 < w <= 160 else LABOUR["tile"]
    return LABOUR["tile"] if WALL_TYPE == "tile" else LABOUR["masonry"]


# Retail market prices (HomePro, checked 28 Nov 2026), converted to ex-VAT (÷1.07)
# because Factor F already adds VAT. Per piece.
MARKET_PRICES = {
    "aac_block": (round(45 / 1.07, 2), "HomePro อิฐมวลเบา DIAMOND 20x60x7.5 ฿22.25–45 ตามพื้นที่ ใช้ค่าสูง ฿45 (29 พ.ย. 69)"),
    "concrete_block": (round(13 / 1.07, 2), "HomePro อิฐบล็อก DSQUARE 19x39x7 ฿6–13 ตามพื้นที่ ใช้ค่าสูง ฿13 (29 พ.ย. 69)"),
    "terracotta_tile": (round(2094.23 / 8 / 1.07, 2), "ราคาตลาด HomePro KENZAI 5x20 นิ้ว ฿2,094.23/กล่อง 8 แผ่น (29 พ.ย. 69)"),
    "blue_ceramic_tile": (round(67 / 36 / 1.07, 2), "ราคาตลาด HomePro โมเสค COTTO 30x30 ฿67/แผ่น = 36 ชิ้น 5x5 ซม. (29 พ.ย. 69)"),
    "cotto_tangerine_green_hyg": (round(335 / 10 / 1.07, 2), "ราคาตลาด HomePro ฿335/กล่อง 10 แผ่น (28 พ.ย. 69)"),
    "mstone_porcelain": (round(999 / 4 / 1.07, 2), "ราคาตลาด HomePro ฿999/กล่อง 4 แผ่น (28 พ.ย. 69)"),
    "glass_block": (round(50 / 1.07, 2), "ราคาตลาด HomePro ฿50/ก้อน 19x19x8 ซม. (28 พ.ย. 69)"),
}


def material_price_for(row, use_custom=True):
    key = str(row.get("material_key", ""))
    custom = st.session_state.get("custom_prices", {}).get(key) if use_custom else None
    if custom is not None:
        return float(custom), "ราคาที่ผู้ใช้กรอก"
    if key in {"original_brick_reference", "thai_clay_brick"}:
        return BRICK_PRICE, "สนค. อิฐมอญ 7x16x3.5 ซม."
    if key in MARKET_PRICES:
        return MARKET_PRICES[key]
    return 0.0, "สืบราคา"


# Factor F งานก่อสร้างอาคาร, กรมบัญชีกลาง ว481: เงินล่วงหน้า 0%, ประกันผลงาน 0%, ดอกเบี้ย 6%/ปี, VAT 7%
FACTOR_F_TABLE = [  # (ค่างานต้นทุน ล้านบาท, Factor ไม่รวม VAT, Factor F รวม VAT)
    (0.5, 1.2218, 1.3073), (1, 1.2196, 1.3049), (2, 1.2182, 1.3034), (5, 1.2152, 1.3002),
    (10, 1.2096, 1.2942), (15, 1.1700, 1.2519), (20, 1.1698, 1.2516), (25, 1.1446, 1.2247),
    (30, 1.1368, 1.2163), (40, 1.1364, 1.2159), (50, 1.1363, 1.2158), (60, 1.1262, 1.2050),
    (100, 1.1258, 1.2046), (200, 1.1226, 1.2011), (300, 1.1169, 1.1950), (500, 1.1060, 1.1834),
]


def factor_f(cost_baht, with_vat=True):
    """Interpolate Factor F by direct cost (CGD rule: proportional between brackets)."""
    m = max(0.0, float(cost_baht)) / 1_000_000.0
    col = 2 if with_vat else 1
    if m <= FACTOR_F_TABLE[0][0]:
        return FACTOR_F_TABLE[0][col]
    for lo, hi in zip(FACTOR_F_TABLE, FACTOR_F_TABLE[1:]):
        if m <= hi[0]:
            t = (m - lo[0]) / (hi[0] - lo[0])
            return lo[col] + t * (hi[col] - lo[col])
    return 1.1787 if with_vat else 1.1016


def build_boq(row, pieces, area_m2, waste_pct, mortar_bags_m2):
    """Rows in the ปร.4 layout: รายการ, จำนวน, หน่วย, ค่าวัสดุ/หน่วย, ค่าแรง/หน่วย, หมายเหตุ."""
    import pandas as pd

    procedural = str(row.get("mode", "")) == "procedural_fill" or int(pieces) == 0
    price, price_src = material_price_for(row)
    lab, lab_name = labour_for(row)
    lines = []
    if procedural:
        key = str(row.get("material_key", ""))
        cem, lime, sand, clay, mix = PATCH_MIX.get(key, PATCH_MIX["lime_mortar"])
        vol = area_m2 * PATCH_THICK_M * (1 + waste_pct / 100.0)
        note = f"{mix} หนา {PATCH_THICK_M * 100:.0f} ซม."
        if cem:
            lines.append(["ปูนซีเมนต์ผสม (50 กก.)", round(vol * cem / 50, 3), "ถุง", CEMENT_BAG_PRICE, 0.0, "สนค. · " + note])
        if lime:
            lines.append(["ปูนขาว (25 กก.)", round(vol * lime / 25, 3), "ถุง", LIME_BAG_PRICE, 0.0, "HomePro เขาขาว ฿209 · " + note])
        if sand:
            lines.append(["ทรายละเอียด (10 กก.)", round(vol * sand / 10, 3), "ถุง", SAND_BAG_PRICE, 0.0, "HomePro ONGROUND ฿36"])
        if clay:
            lines.append(["ดินเหนียว (จากแหล่งในพื้นที่)", round(vol * clay, 4), "ลบ.ม.", 0.0, 0.0, "ดินในพื้นที่ ไม่มีค่าวัสดุ"])
    else:
        if str(row.get("material_key", "")) in CUT_TO_COURSE:
            # pieces are brick-course cuts; one block face yields (W x H) / (ref brick W x H) of them
            per_block = max(1.0, float(row.get("width_mm", 1)) * float(row.get("height_mm", 1)) / (REF_W_MM * REF_H_MM))
            qty = int(np.ceil(pieces / per_block * (1 + waste_pct / 100.0)))
            lines.append([f"วัสดุซ่อม {row['label']} ตัดตามแนวอิฐเดิม {pieces} ชิ้น (เผื่อเสีย {waste_pct:.0f}%)", qty, "ก้อน",
                          price, 0.0, price_src])
        else:
            qty = int(np.ceil(pieces * (1 + waste_pct / 100.0)))
            lines.append([f"วัสดุซ่อม {row['label']} (เผื่อเสีย {waste_pct:.0f}%)", qty, "ก้อน/แผ่น", price, 0.0, price_src])
    if str(row.get("material_key", "")) == "aac_block" and not procedural:
        lines.append(["ปูนก่ออิฐมวลเบา (20 กก.)", round(area_m2 * AAC_MORTAR_BAGS_M2, 2), "ถุง",
                      round(200 / 1.07, 2), 0.0, "HomePro จิงโจ้ 2 IN 1 ฿129–200 ใช้ค่าสูง · 0.4 ถุง/ตร.ม. (สมมติฐาน)"])
    elif lab_name in {LABOUR["masonry"][1], LABOUR["block"][1]} and not procedural:
        lines.append(["ปูนซีเมนต์ผสม งานก่อ/ฉาบ (50 กก.)", round(area_m2 * mortar_bags_m2, 2), "ถุง",
                      CEMENT_BAG_PRICE, 0.0, "สนค. เฉลี่ยทั้งประเทศ"])
    lines.append([f"ค่าแรง {lab_name}", round(area_m2, 3), "ตร.ม.", 0.0, float(lab), "กรมบัญชีกลาง ว 480"])
    df = pd.DataFrame(lines, columns=["รายการ", "จำนวน", "หน่วย", "ค่าวัสดุ/หน่วย", "ค่าแรง/หน่วย", "หมายเหตุ"])
    df.insert(0, "ลำดับ", range(1, len(df) + 1))
    return df


# Embodied carbon (A1-A3 = TGO CFP scope B2B, cradle-to-gate), valid certificates, thaicarbonlabel.tgo.or.th catalog
TGO_CF = {
    "cement_bag": (743 * 50 / 1000, "ปูนซีเมนต์ไฮดรอลิก GU ราชสีห์แดงเพาเวอร์แมกซ์ 743 kgCO₂e/ตัน (TGO CFP FY26-645-6629, B2B)"),
    "sand_bag": (3.64 * 10 / 1000, "ทรายคอนกรีต 3.64 kgCO₂e/ตัน (TGO CFP FY26-654-6653, B2B)"),
    "aac_m3": (190.0, "อิฐมวลเบาคิวคอน G2 190 kgCO₂e/ลบ.ม. (TGO CFP FY25-244-03-1946, B2B)"),
    "block_m3": (169.0, "คอนกรีตบล็อก หนา 7 ซม. มอก. 169 kgCO₂e/ลบ.ม. (TGO CFP FY26-543-4835, B2B, คิดปริมาตรภายนอกก้อน)"),
}


def boq_carbon(bd):
    """kgCO2e of the BOQ lines that have a TGO B2B value, plus which lines have none."""
    kg, missing = 0.0, []
    for _, ln in bd.iterrows():
        name, qty = str(ln["รายการ"]), float(ln["จำนวน"])
        if name.startswith("ปูนซีเมนต์ผสม"):
            kg += qty * TGO_CF["cement_bag"][0]
        elif name.startswith("ทรายละเอียด"):
            kg += qty * TGO_CF["sand_bag"][0]
        elif name.startswith("วัสดุซ่อม อิฐมวลเบา"):
            kg += qty * 0.20 * 0.60 * 0.075 * TGO_CF["aac_m3"][0]
        elif name.startswith("วัสดุซ่อม อิฐบล็อก"):
            kg += qty * 0.19 * 0.39 * 0.07 * TGO_CF["block_m3"][0]
        elif name.startswith("ค่าแรง") or name.startswith("ดินเหนียว"):
            continue
        else:
            missing.append(name.split(" (")[0].replace("วัสดุซ่อม ", ""))
    return kg, missing


def boq_amounts(df):
    df = df.copy()
    df["ค่าวัสดุ (บาท)"] = df["จำนวน"] * df["ค่าวัสดุ/หน่วย"]
    df["ค่าแรงงาน (บาท)"] = df["จำนวน"] * df["ค่าแรง/หน่วย"]
    df["รวมวัสดุ+แรงงาน (บาท)"] = df["ค่าวัสดุ (บาท)"] + df["ค่าแรงงาน (บาท)"]
    return df


# ---------------------------------------------------------------- UI
st.markdown(
    """
    <style>
    :root {
        --paper: #f7f8f5;
        --panel: #ffffff;
        --sidebar: #f1f2ed;
        --ink: #111512;
        --muted: #667069;
        --line: #dfe3dc;
        --brick: #a84b35;
        --brick-dark: #743326;
        --stone: #3f5148;
        --blue: #315c4d;
        --soft-blue: #e8f0eb;
        --research: #111512;
        --heritage: #b9aa92;
        --field: #eef0eb;
    }
    html, body, [class*="css"], .stApp {
        font-family: "Aptos", "Inter", "Helvetica Neue", Arial, sans-serif;
    }
    .stApp {
        background: var(--paper);
        color: var(--ink);
    }
    .block-container {
        max-width: 1440px;
        padding-top: 1.4rem;
        padding-bottom: 4rem;
    }
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }
    h1 {
        font-size: clamp(2.25rem, 5vw, 4.6rem) !important;
        letter-spacing: 0 !important;
        margin-bottom: 0.2rem !important;
        font-weight: 680 !important;
        line-height: 0.98 !important;
    }
    h2 {
        font-size: clamp(1.55rem, 2.5vw, 2.3rem) !important;
        letter-spacing: 0 !important;
        font-weight: 650 !important;
    }
    h3 {
        font-size: 1.14rem !important;
        letter-spacing: 0 !important;
    }
    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"],
    [data-testid="stCaptionContainer"],
    label, p, span {
        color: var(--ink);
    }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
        color: var(--ink);
    }
    [data-baseweb="input"] {
        background: #ffffff;
        border: 1px solid #cfd5cd;
        border-radius: 4px;
    }
    [data-baseweb="input"] input,
    [data-baseweb="input"] textarea {
        color: var(--ink);
        background: #ffffff;
    }
    [data-baseweb="radio"] div,
    [data-baseweb="checkbox"] div {
        color: var(--ink);
    }
    [data-baseweb="slider"] [role="slider"] {
        background-color: var(--brick);
        border-color: var(--brick);
    }
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(247,248,245,0.96);
        border-bottom: 1px solid var(--line);
        gap: 3px;
        overflow-x: auto;
        flex-wrap: nowrap;
        position: sticky;
        top: 0;
        z-index: 8;
        padding-top: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #515b54;
        background: transparent;
        border-radius: 0;
        padding: 12px 15px;
        font-size: 0.9rem;
    }
    .stTabs [aria-selected="true"] {
        color: var(--ink) !important;
        background: transparent;
        border-bottom: 3px solid var(--stone) !important;
        font-weight: 700;
    }
    div[data-testid="stImage"] {
        background: var(--panel);
        border: 1px solid var(--line);
        padding: 6px;
        border-radius: 10px;
        overflow: hidden;
    }
    div[data-testid="stImage"] img {
        object-fit: contain;
        border-radius: 8px;
    }
    div.stButton > button,
    div[data-testid="stButton"] > button,
    button[kind="secondary"] {
        background: #ffffff !important;
        color: var(--ink) !important;
        border: 1px solid #aaa397 !important;
        border-radius: 4px;
        font-weight: 650;
        min-height: 38px;
        box-shadow: none;
    }
    div.stButton > button:hover,
    div[data-testid="stButton"] > button:hover,
    button[kind="secondary"]:hover {
        background: #f1eee8 !important;
        border-color: var(--stone) !important;
        color: var(--ink) !important;
    }
    button[kind="primary"] {
        background: var(--ink) !important;
        color: #ffffff !important;
        border: 1px solid var(--ink) !important;
        border-radius: 4px;
        font-weight: 750;
        min-height: 40px;
    }
    button[kind="primary"]:hover {
        background: var(--stone) !important;
        color: #ffffff !important;
    }
    div[data-testid="stMetric"],
    div[data-testid="stDataFrame"],
    div[data-testid="stTable"] {
        background: var(--panel);
        border-radius: 7px;
    }
    [data-testid="stMetric"] {
        border: 1px solid #ece6dc;
        padding: 12px 14px;
        border-radius: 10px;
        box-shadow: 0 1px 0 rgba(30, 30, 30, 0.03);
    }
    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: 0.84rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.7rem;
        letter-spacing: 0 !important;
    }
    .stAlert {
        color: var(--ink);
    }
    .gmasf-appbar {
        margin: 0 0 1.15rem 0;
        padding: 28px 0 24px 0;
        border-top: 1px solid var(--ink);
        border-bottom: 1px solid var(--line);
        background: transparent;
        display: grid;
        grid-template-columns: minmax(0, 1.5fr) minmax(360px, 0.8fr);
        align-items: end;
        gap: 32px;
    }
    .gmasf-brandline {
        display: flex;
        align-items: flex-start;
        flex-direction: column;
        gap: 6px;
        flex-wrap: wrap;
        font-size: 0.92rem;
        color: var(--muted);
    }
    .match-kicker {
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.74rem;
        color: var(--stone);
        font-weight: 760;
    }
    .match-title {
        display: block;
        max-width: 850px;
        font-size: clamp(2rem, 4vw, 4.15rem);
        line-height: 0.98;
        color: var(--ink);
        font-weight: 680;
        margin: 6px 0 10px 0;
    }
    .match-subtitle {
        color: var(--muted);
        max-width: 760px;
        line-height: 1.55;
        font-size: 1rem;
    }
    .gmasf-pill {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-height: 28px;
        padding: 4px 10px;
        border-radius: 999px;
        background: #f1eee8;
        border: 1px solid #ded7cb;
        color: #30343a;
        font-weight: 650;
        white-space: nowrap;
    }
    .gmasf-pill.primary {
        background: var(--soft-blue);
        color: #174a9b;
        border-color: #c8d9ff;
    }
    .gmasf-stepbar {
        display: grid;
        grid-template-columns: 0.8fr 1fr 1.35fr 1fr;
        gap: 0;
        overflow-x: auto;
        padding: 0;
        max-width: 100%;
        border-top: 1px solid var(--line);
    }
    .gmasf-step {
        padding: 10px 6px 2px 6px;
        border-radius: 0;
        background: transparent;
        border: 0;
        color: #414851;
        font-size: 0.78rem;
        font-weight: 650;
        white-space: nowrap;
    }
    .gmasf-step { border-top: 3px solid var(--ph, #999) !important; }
    .gmasf-step strong { color: var(--ph, #999) !important; }
    .gmasf-step:not(:last-child) strong::after { content: "  →"; color: #9aa1a8; }
    .ph1 { --ph: #6d7f8f; } .ph2 { --ph: #3d5a80; } .ph3 { --ph: #b5523b; } .ph4 { --ph: #2f6b4f; }
    div[role="tablist"] { padding-top: 24px !important; gap: 0 !important; }
    div[role="tablist"] > div[role="tab"] { position: relative; border-top: 3px solid var(--ph, #ccc); padding: 8px 14px 8px 2px !important; margin: 0 !important; }
    div[role="tablist"] > div[role="tab"]:nth-child(1) { --ph: #6d7f8f; }
    div[role="tablist"] > div[role="tab"]:nth-child(2), div[role="tablist"] > div[role="tab"]:nth-child(3) { --ph: #3d5a80; }
    div[role="tablist"] > div[role="tab"]:nth-child(4), div[role="tablist"] > div[role="tab"]:nth-child(5) { --ph: #b5523b; }
    div[role="tablist"] > div[role="tab"]:nth-child(6), div[role="tablist"] > div[role="tab"]:nth-child(7) { --ph: #2f6b4f; }
    div[role="tablist"] > div[role="tab"]:nth-child(1)::before { content: "1 SCAN"; }
    div[role="tablist"] > div[role="tab"]:nth-child(2)::before { content: "2 ANALYZE"; }
    div[role="tablist"] > div[role="tab"]:nth-child(4)::before { content: "3 PLAN"; }
    div[role="tablist"] > div[role="tab"]:nth-child(6)::before { content: "4 REPORT"; }
    div[role="tablist"] > div[role="tab"][aria-selected="true"] {
        background: var(--ph) !important; color: #fff !important; border-radius: 9px 9px 0 0;
        border-bottom: 0 !important; padding-left: 12px !important;
    }
    div[role="tablist"] > div[role="tab"][aria-selected="true"] p { color: #fff !important; font-weight: 700; }
    div[role="tablist"] > div[role="tab"]:hover { background: rgba(0,0,0,.04); border-radius: 9px 9px 0 0; }
    div.stButton > button, div[data-testid="stButton"] > button, div[data-testid="stDownloadButton"] > button {
        border-radius: 9px !important;
    }
    [data-testid="stMetric"] { border-radius: 14px !important; }
    div[data-testid="stImage"] { border-radius: 14px !important; }
    div[role="tablist"] > div[role="tab"]::before {
        position: absolute; top: -21px; left: 2px; font-size: 0.66rem; font-weight: 700;
        letter-spacing: 0.08em; color: var(--ph); white-space: nowrap;
    }
    .gmasf-step strong {
        display: block;
        color: var(--brick);
        margin-right: 4px;
        margin-bottom: 3px;
        font-size: 0.68rem;
    }
    .gmasf-phone-note {
        margin: -0.35rem 0 1.1rem 0;
        color: var(--muted);
        font-size: 0.9rem;
    }
    .match-quickbar {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1px;
        background: var(--line);
        border: 1px solid var(--line);
        margin: 0 0 1.15rem 0;
    }
    .match-card {
        background: #fff;
        border: 0;
        border-radius: 0;
        padding: 16px 17px;
        min-height: 92px;
    }
    .match-card b {
        display: block;
        font-size: 0.88rem;
        margin-bottom: 4px;
        color: var(--stone);
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .match-card span {
        display: block;
        color: var(--muted);
        font-size: 0.82rem;
        line-height: 1.35;
    }
    div[data-testid="stFileUploader"] section {
        background: #ffffff;
        border: 1px dashed #aeb7ae;
        border-radius: 4px;
    }
    [data-baseweb="select"] > div {
        background: #ffffff;
        border-radius: 4px;
        border-color: transparent;
        min-height: 42px;
    }
    [data-baseweb="input"] {
        min-height: 42px;
    }
    @media (max-width: 760px) {
        .block-container {
            padding: 0.85rem 0.75rem 5.25rem 0.75rem;
        }
        h1 {
            font-size: 2rem !important;
            line-height: 1.18 !important;
        }
        h2 {
            font-size: 1.12rem !important;
        }
        h3 {
            font-size: 1rem !important;
        }
        .gmasf-appbar {
            display: block;
            padding: 20px 0 16px 0;
        }
        .match-title {
            font-size: 2.35rem;
            line-height: 1;
        }
        .match-subtitle {
            font-size: 0.91rem;
        }
        .gmasf-stepbar {
            width: 100%;
            margin-top: 20px;
            min-width: 0;
            grid-template-columns: 1fr 1fr;
            row-gap: 6px;
        }
        .match-quickbar {
            grid-template-columns: 1fr 1fr;
        }
        .gmasf-step {
            font-size: 0.72rem;
            padding: 8px 5px 2px 5px;
        }
        .stTabs [data-baseweb="tab"] {
            padding: 9px 10px;
            font-size: 0.86rem;
            white-space: nowrap;
        }
        div[data-testid="stImage"] {
            padding: 4px;
            border-radius: 9px;
        }
        div.stButton > button,
        div[data-testid="stButton"] > button,
        button[kind="secondary"],
        button[kind="primary"] {
            width: 100%;
            min-height: 44px;
        }
        [data-testid="stMetric"] {
            padding: 10px 11px;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.32rem;
        }
        [data-testid="stSidebar"] {
            width: min(92vw, 360px) !important;
        }
    }
    
    .match-section-note {color: var(--muted); font-size: 0.92rem; margin: 0.2rem 0 0.8rem 0;}
    .match-next {margin-top: 0.6rem; padding: 10px 14px; background: var(--soft-blue); border-left: 3px solid var(--stone); font-size: 0.92rem;}
    </style>
    """,
    unsafe_allow_html=True,
)
_HERO_BG = (Path(__file__).parent / "assets" / "hero_bg.txt").read_text().strip()
st.markdown(
    f"""
    <style>
    .mx-hero {{
        position: relative; overflow: hidden; border-radius: 18px; margin: 4px 0 18px 0;
        padding: 34px 34px 26px 34px; color: #fff;
        background: linear-gradient(100deg, rgba(20,22,26,.92) 0%, rgba(20,22,26,.78) 48%, rgba(20,22,26,.35) 100%),
                    url("data:image/jpeg;base64,{_HERO_BG}") center/cover;
        box-shadow: 0 10px 30px rgba(20,20,20,.18);
    }}
    .mx-kicker {{ font-size:.72rem; letter-spacing:.16em; text-transform:uppercase; color:#e9b49f; font-weight:700; }}
    .mx-title {{ font-size: clamp(2rem, 4.4vw, 3.6rem); line-height:1.0; font-weight:760; margin:8px 0 10px 0; color:#fff; }}
    .mx-sub {{ max-width: 640px; color: rgba(255,255,255,.86); line-height:1.55; font-size:.98rem; }}
    .mx-chips {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:16px; }}
    .mx-chip {{ font-size:.78rem; padding:5px 11px; border-radius:999px; background:rgba(255,255,255,.12);
               border:1px solid rgba(255,255,255,.22); color:#fff; backdrop-filter: blur(4px); white-space:nowrap; }}
    .mx-flow {{ display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:12px; margin: 0 0 14px 0; }}
    .mx-step {{ position:relative; background:#fff; border:1px solid #ebe5da; border-radius:14px; padding:14px 14px 12px 14px;
               border-top:4px solid var(--ph); box-shadow: 0 2px 8px rgba(30,30,30,.04); }}
    .mx-step:not(:last-child)::after {{ content:"→"; position:absolute; right:-12px; top:38%; color:#b8b1a6; font-size:1rem; z-index:2; }}
    .mx-step .n {{ display:inline-flex; width:26px; height:26px; border-radius:50%; align-items:center; justify-content:center;
                  background:var(--ph); color:#fff; font-weight:800; font-size:.8rem; margin-right:8px; }}
    .mx-step .t {{ font-weight:800; letter-spacing:.08em; font-size:.8rem; color:var(--ph); }}
    .mx-step .d {{ display:block; margin-top:8px; color:#4b5158; font-size:.84rem; line-height:1.45; }}
    .mx-step .tabs {{ display:block; margin-top:8px; font-size:.72rem; color:#8a8f95; }}
    .ph1 {{ --ph:#6d7f8f; }} .ph2 {{ --ph:#3d5a80; }} .ph3 {{ --ph:#b5523b; }} .ph4 {{ --ph:#2f6b4f; }}
    .mx-phase {{ display:flex; align-items:center; gap:10px; margin: 2px 0 10px 0; }}
    .mx-phase .pill {{ background:var(--ph); color:#fff; font-weight:800; font-size:.7rem; letter-spacing:.1em;
                      padding:4px 10px; border-radius:999px; }}
    .mx-phase .hint {{ color:#5d636a; font-size:.9rem; }}
    @media (max-width: 760px) {{
        .mx-hero {{ padding: 24px 20px 20px 20px; border-radius: 14px; }}
        .mx-flow {{ grid-template-columns: 1fr 1fr; }}
        .mx-step:nth-child(2)::after {{ display:none; }}
        .mx-step .d {{ display:none; }}
        .mx-step {{ padding: 10px 12px; }}
        .mx-chip:nth-child(n+5) {{ display:none; }}
        .mx-sub {{ font-size: .9rem; }}
    }}
    </style>
    <div class="mx-hero">
        <div class="mx-kicker">MATCH · Material compatibility</div>
        <div class="mx-title">Repair with context.</div>
        <div class="mx-sub"><b>Intelligent Material Compatibility and Repair Planning Platform.</b>
        จากภาพถ่ายผนังหนึ่งภาพ สู่แผนซ่อมที่วัดได้ — ตรวจความเสียหาย นับอิฐที่ขาด เทียบวัสดุ ประมาณราคา และดูผลบนผนังจริงด้วย AR</div>
        <div class="mx-chips">
            <span class="mx-chip">📷 Phone photo</span><span class="mx-chip">🧠 SAM 2.1 segmentation</span>
            <span class="mx-chip">🧱 Brick &amp; tile walls</span><span class="mx-chip">💰 Thai BOQ (ปร.4/ปร.5)</span>
            <span class="mx-chip">⚖️ กฎกระทรวงฉบับที่ 11</span><span class="mx-chip">🌱 TGO carbon</span>
            <span class="mx-chip">📐 DXF / IFC</span><span class="mx-chip">📱 AR on site</span>
        </div>
    </div>
    <div class="mx-flow">
        <div class="mx-step ph1"><span class="n">1</span><span class="t">SCAN</span>
            <span class="d">ถ่ายภาพผนังด้วยมือถือ หรือใช้ภาพตัวอย่าง</span><span class="tabs">Capture</span></div>
        <div class="mx-step ph2"><span class="n">2</span><span class="t">ANALYZE</span>
            <span class="d">AI เสนอจุดเสียหาย (หรือแตะเอง) + แตะอิฐดี 1 ก้อน — AI หาขอบเขตและจำนวนอิฐที่ขาด</span><span class="tabs">Segment · Estimate</span></div>
        <div class="mx-step ph3"><span class="n">3</span><span class="t">PLAN</span>
            <span class="d">เทียบวัสดุซ่อม และทางเลือก adaptive reuse พร้อมตรวจกฎหมายและคาร์บอน</span><span class="tabs">Compare · Adaptive reuse</span></div>
        <div class="mx-step ph4"><span class="n">4</span><span class="t">REPORT</span>
            <span class="d">BOQ ราคากลาง ไฟล์ CAD/BIM และดูผลซ่อมบนผนังจริงด้วย AR</span><span class="tabs">Report · AR Preview</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar settings
GRID_DEFAULTS = {"g_threshold": 0.50, "g_mortar_x": 0.08, "g_mortar_y": 0.18, "g_offset_x": 0, "g_offset_y": 0}
# Settings calibrated on the demo wall (Song Wat): reproduce the 12-brick repair grid from the lab study.
DEMO_GRID = {"g_threshold": 0.30, "g_mortar_x": 0.08, "g_mortar_y": 0.12, "g_offset_x": 48, "g_offset_y": -16}


def own_photo():
    if st.session_state.get("use_demo"):
        st.session_state["use_demo"] = False
        st.session_state.update(GRID_DEFAULTS)


def use_demo_wall():
    st.session_state["use_demo"] = True
    st.session_state.update(DEMO_GRID)


with st.sidebar:
    st.subheader("Wall type")
    wall_label = st.radio("ประเภทผนัง · Wall type", ["ผนังอิฐ · Brick wall", "ผนังกระเบื้อง · Tile wall"], index=0,
                          help="Brick walls are repaired with brick units and mortar patches; tile walls with tiles.")
    WALL_TYPE = "tile" if "Tile" in wall_label else "brick"
    _ref_default = (200, 50) if WALL_TYPE == "brick" else (100, 100)
    _rc1, _rc2 = st.columns(2)
    REF_W_MM = int(_rc1.number_input("Ref. unit W mm", 10, 2000, _ref_default[0], 5, key=f"ref_w_{WALL_TYPE}"))
    REF_H_MM = int(_rc2.number_input("Ref. unit H mm", 10, 2000, _ref_default[1], 5, key=f"ref_h_{WALL_TYPE}"))
    st.subheader("Brick grid")
    bond = st.selectbox("Brick bond pattern", core.BOND_PATTERNS[:7], index=0)
    for _k, _v in GRID_DEFAULTS.items():
        st.session_state.setdefault(_k, _v)
    threshold = st.slider("Overlap threshold", 0.10, 0.95, step=0.05, key="g_threshold")
    mortar_x = st.slider("Mortar X ratio", 0.0, 0.30, step=0.01, key="g_mortar_x")
    mortar_y = st.slider("Mortar Y ratio", 0.0, 0.50, step=0.01, key="g_mortar_y")
    offset_x = st.slider("Grid offset X px", -100, 100, step=1, key="g_offset_x")
    offset_y = st.slider("Grid offset Y px", -60, 60, step=1, key="g_offset_y")
    st.subheader("Visualization")
    style_label = st.radio("Visualization style", list(VIS_STYLES), index=0)
    layout_mode = st.selectbox("Grid mode", GRID_MODES, index=0)
    show_grid = st.checkbox("Show grid lines", value=True)
    line = st.selectbox("Line color", list(LINE_COLORS), index=0)
    show_boundary = st.checkbox("Show boundary", value=False)
    texture_source = st.selectbox("Texture source", TEXTURE_SOURCES, index=0)
    blend_mode = st.selectbox("Blend mode", BLEND_MODES, index=0)
    full_threshold = st.slider("Full tile coverage", 0.70, 1.00, 0.95, 0.01)
    feather = st.slider("Feather px", 1, 25, 9, 1)
    st.subheader("Material catalog")
    with st.expander("Add material to catalog", expanded=False):
        st.caption("อัปโหลดภาพวัสดุ + ขนาดจริง + ราคา เพื่อเพิ่มเป็นทางเลือก (เฉพาะ session นี้)")
        with st.form("add_material", clear_on_submit=True):
            new_label = st.text_input("ชื่อวัสดุ (Label)")
            cw, ch = st.columns(2)
            new_w = cw.number_input("กว้าง mm", 10.0, 2000.0, 200.0, 5.0)
            new_h = ch.number_input("สูง mm", 10.0, 2000.0, 50.0, 5.0)
            new_cat = st.selectbox("ประเภท", ["masonry_substitute", "tile", "contemporary_infill", "compatible_repair"])
            new_price = st.number_input("ราคา บาท/ชิ้น (ถ้ามี)", 0.0, 100000.0, 0.0, 0.5)
            new_tex = st.file_uploader("Texture image", type=["jpg", "jpeg", "png", "webp"])
            if st.form_submit_button("Add material") and new_label and new_tex is not None:
                tex_dir = Path("/tmp/match_custom_textures")
                tex_dir.mkdir(parents=True, exist_ok=True)
                key = "user_" + core.normalize_texture_name(new_label)
                tex_path = tex_dir / f"{key}{Path(new_tex.name).suffix.lower() or '.png'}"
                tex_path.write_bytes(new_tex.getvalue())
                st.session_state.setdefault("custom_materials", []).append({
                    "material_key": key, "label": new_label, "source": "user_catalog", "category": new_cat,
                    "mode": "texture_tile", "width_mm": float(new_w), "height_mm": float(new_h),
                    "texture_file": tex_path.name, "resolved_texture": str(tex_path), "wall_type": WALL_TYPE,
                })
                if new_price > 0:
                    st.session_state.setdefault("custom_prices", {})[key] = float(new_price)
                st.success(f"Added {new_label}")
        for m in st.session_state.get("custom_materials", []):
            st.caption(f"• {m['label']} ({m['width_mm']:.0f}×{m['height_mm']:.0f} mm)")
est = {"bond": bond, "threshold": float(threshold), "mortar_x": float(mortar_x), "mortar_y": float(mortar_y),
       "offset_x": int(offset_x), "offset_y": int(offset_y)}
vis = {"layout": layout_mode, "texture": texture_source, "blend": blend_mode, "style": VIS_STYLES[style_label],
       "full_threshold": float(full_threshold), "show_grid": bool(show_grid), "line": line,
       "feather": int(feather), "boundary": bool(show_boundary)}

tab_capture, tab_segment, tab_estimate, tab_compare, tab_adapt, tab_report, tab_ar = st.tabs(
    ["Capture", "Segment", "Estimate", "Compare", "Adaptive reuse", "Report", "AR Preview"]
)
NEED_PHOTO = "ถ่ายภาพในแท็บ Capture (SCAN) ก่อน · Take a photo in Capture first."
NEED_TAPS = "แตะจุดเสียหาย 🔴 และอิฐที่ดี 🔵 ในแท็บ Segment (ANALYZE) ก่อน · Tap the damage and one good brick in Segment first."

# 01 Capture ---------------------------------------------------------------
img = None
with tab_capture:
    st.markdown('<div class="mx-phase ph1"><span class="pill">1 SCAN</span><span class="hint">ถ่ายภาพผนัง หรือกดใช้ภาพตัวอย่าง</span></div>', unsafe_allow_html=True)
    st.subheader("Capture the wall")
    st.markdown('<div class="match-section-note">บนมือถือ แตะ <b>Upload</b> แล้วเลือก <b>ถ่ายภาพ / Take Photo</b> · On a phone, tap Upload and choose Take Photo.</div>', unsafe_allow_html=True)
    photo = st.file_uploader("Upload wall image", type=["jpg", "jpeg", "png", "webp", "heic"], on_change=own_photo)
    demo_path = Path(core.DEFAULT_IMAGE)
    if photo is None and demo_path.exists():
        st.button("หรือใช้ภาพตัวอย่าง (Use demo wall)", on_click=use_demo_wall)
    raw = None
    if photo is not None:
        raw = photo.getvalue()
        st.session_state["use_demo"] = False
    elif st.session_state.get("use_demo") and demo_path.exists():
        raw = demo_path.read_bytes()
    if raw is not None:
        img_key = hashlib.sha1(raw).hexdigest()[:16]
        if st.session_state.get("img_key") != img_key:
            st.session_state["img_key"] = img_key
            st.session_state["img"] = prepare_image(raw)
            st.session_state.pop("emb", None)
            reset_taps()
        img = st.session_state["img"]
        if "emb" not in st.session_state:
            with st.spinner("AI กำลังอ่านภาพ (ครั้งแรกอาจใช้เวลา ~1 นาที) · Reading the image…"):
                t0 = time.time()
                try:
                    st.session_state["emb"] = compute_embedding(img)
                    st.session_state["emb_time"] = time.time() - t0
                except Exception as err:
                    st.error(f"Could not run SAM: {err}")
        st.image(img, caption=f"Input wall image · {img.shape[1]}×{img.shape[0]} px · read in {st.session_state.get('emb_time', 0):.1f} s", width="stretch")
        st.markdown('<div class="match-next">ต่อไป ➜ แท็บ <b>Segment</b> · Next: open Segment.</div>', unsafe_allow_html=True)

emb = st.session_state.get("emb") if img is not None else None
img_key = st.session_state.get("img_key", "none")

# 02 Segment ---------------------------------------------------------------
damage_mask = brick_mask = None
overlay = None
with tab_segment:
    st.markdown('<div class="mx-phase ph2"><span class="pill">2 ANALYZE</span><span class="hint">กด ✨ ให้ AI หาจุดเสียหาย (หรือแตะ 🔴 เอง) แล้วแตะ 🔵 อิฐที่ดี 1 ก้อน</span></div>', unsafe_allow_html=True)
    st.subheader("Segment damage and reference brick")
    if img is None or emb is None:
        st.info(NEED_PHOTO)
    else:
        st.session_state.setdefault("damage_pts", [])
        st.session_state.setdefault("brick_pts", [])
        st.session_state.setdefault("damage_choice", 0)
        st.session_state.setdefault("brick_choice", 0)
        _round = int(st.session_state.get("sug_round", 0))
        if st.button("✨ AI หาจุดเสียหายอัตโนมัติ (Auto-detect)" if _round == 0 else "✨ ให้ AI หาใหม่ (Re-detect)",
                     help="SAM 2.1 proposes likely damage areas. Check them; if wrong, cycle, re-detect or tap."):
            with st.spinner("AI กำลังหาบริเวณที่น่าจะเสียหาย… · Looking for likely damage…"):
                try:
                    sug = suggest_damage(emb, img, jitter=0.0 if _round == 0 else ((_round * 0.37) % 1.0) - 0.5)
                except Exception as err:
                    sug = []
                    st.error(f"Auto-detect failed: {err}")
            st.session_state["sug_round"] = _round + 1
            if sug:
                st.session_state["damage_opts"] = sug
                st.session_state["damage_pts"] = [mask_center(sug[0])]
                st.session_state["damage_choice"] = 0
                st.session_state["damage_auto"] = True
                st.rerun()
            else:
                st.warning("AI ไม่พบบริเวณที่ชัดเจน — แตะ 🔴 บนรูปเพื่อเลือกเอง · Nothing clear found; tap the damage instead.")
        mode = st.radio(
            "Tap target",
            ["🔴 จุดที่เสียหาย (Damage)", "🔵 อิฐที่ดี 1 ก้อน (One good brick)"],
            horizontal=True,
            index=0 if not st.session_state["damage_pts"] else 1,
            key=f"mode_{img_key}_{len(st.session_state['damage_pts']) > 0}",
        )
        tap_damage = mode.startswith("🔴")
        if st.session_state["damage_pts"]:
            if "damage_opts" not in st.session_state:
                ms, sc = predict_masks(emb, st.session_state["damage_pts"])
                st.session_state["damage_opts"] = [ms[i] for i in order_damage(ms, sc)]
            opts = st.session_state["damage_opts"]
            damage_mask = opts[st.session_state["damage_choice"] % len(opts)]
            if st.session_state.get("damage_auto"):
                _c = mask_center(damage_mask)
                if _c:
                    st.session_state["damage_pts"] = [_c]
        if st.session_state["brick_pts"]:
            if "brick_opts" not in st.session_state:
                st.session_state["brick_opts"] = predict_brick(emb, st.session_state["brick_pts"][-1], img.shape)
            opts = st.session_state["brick_opts"]
            brick_mask = opts[st.session_state["brick_choice"] % len(opts)]
        overlay = draw_overlay(img, damage_mask, brick_mask, st.session_state["damage_pts"], st.session_state["brick_pts"])
        click = streamlit_image_coordinates(overlay, width="stretch", key=f"tap_{img_key}")
        if click and click != st.session_state.get("last_click"):
            st.session_state["last_click"] = click
            sx = img.shape[1] / float(click.get("width") or img.shape[1])
            sy = img.shape[0] / float(click.get("height") or img.shape[0])
            pt = (float(click["x"]) * sx, float(click["y"]) * sy)
            if tap_damage:
                if st.session_state.pop("damage_auto", False):
                    st.session_state["damage_pts"] = []   # the user overrides the AI proposal
                st.session_state["damage_pts"].append(pt)
                st.session_state.pop("damage_opts", None)
                st.session_state["damage_choice"] = 0
            else:
                st.session_state["brick_pts"] = [pt]
                st.session_state.pop("brick_opts", None)
                st.session_state["brick_choice"] = 0
            st.rerun()
        c1, c2, c3 = st.columns(3)
        if c1.button("↻ เปลี่ยนรูปทรงแดง", disabled=damage_mask is None, help="Try another damage outline"):
            st.session_state["damage_choice"] += 1
            st.rerun()
        if c2.button("↻ เปลี่ยนรูปทรงน้ำเงิน", disabled=brick_mask is None, help="Try another brick outline"):
            st.session_state["brick_choice"] += 1
            st.rerun()
        if c3.button("ล้างจุด (Clear)"):
            reset_taps()
            st.rerun()
        if st.session_state.get("damage_auto") and damage_mask is not None:
            _n = len(st.session_state["damage_opts"])
            st.info(f"AI เสนอบริเวณที่น่าจะเสียหาย (ข้อเสนอ {st.session_state['damage_choice'] % _n + 1}/{_n}) — โปรดตรวจดูว่าใช่ไหม · "
                    "ถ้าไม่ใช่: กด ↻ เปลี่ยนรูปทรงแดง เพื่อดูข้อเสนอถัดไป, กด ✨ ให้ AI หาใหม่, หรือแตะ 🔴 บนรูปเพื่อเลือกเอง")
        st.caption("แตะจุดเสียหายเพิ่มได้หลายจุดเพื่อขยายพื้นที่สีแดง · Tap more damage points to grow the red area.")
        if brick_mask is not None and float((brick_mask > 0).mean()) > 0.03:
            st.warning("สีน้ำเงินใหญ่กว่าอิฐ 1 ก้อน — กด ↻ เปลี่ยนรูปทรงน้ำเงิน หรือแตะกลางก้อนอิฐที่เห็นชัด "
                       "(ขนาดอิฐนี้ใช้คำนวณสเกลทั้งหมด) · The blue mask looks larger than one brick.")
        if damage_mask is not None and brick_mask is not None:
            st.markdown('<div class="match-next">พร้อมแล้ว ➜ แท็บ <b>Estimate</b> และ <b>Compare</b> · Ready: open Estimate and Compare.</div>', unsafe_allow_html=True)

ready = damage_mask is not None and brick_mask is not None
s = summary = grid = ranking = None
analysis_error = None
if ready:
    try:
        est_fig, summary, grid = run_estimate(img, damage_mask, brick_mask, est)
        s = summary.iloc[0]
        ranking = run_ranking(s)
    except Exception as err:
        analysis_error = err
        ready = False

# 03 Estimate --------------------------------------------------------------
with tab_estimate:
    st.markdown('<div class="mx-phase ph2"><span class="pill">2 ANALYZE</span><span class="hint">ตารางอิฐและจำนวนก้อนที่ต้องซ่อม</span></div>', unsafe_allow_html=True)
    st.subheader("Brick estimate and mortar rhythm")
    if analysis_error is not None:
        st.error(f"วิเคราะห์ไม่สำเร็จ ลองแตะใหม่ · Analysis failed, try tapping again. ({analysis_error})")
    elif not ready:
        st.info(NEED_TAPS)
    else:
        px_per_mm_x = max(1e-6, float(s["brick_width_px"]) / REF_W_MM)
        px_per_mm_y = max(1e-6, float(s["brick_height_px"]) / REF_H_MM)
        area_m2 = float((damage_mask > 0).sum()) / (px_per_mm_x * px_per_mm_y) / 1_000_000.0
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Estimated bricks", int(s["estimated_missing_bricks"]))
        m2.metric("Damage area", f"{area_m2:.2f} m²")
        m3.metric("Brick body", f"{int(s['brick_width_px'])} x {int(s['brick_height_px'])} px")
        m4.metric("Module step", f"{int(s['step_x_px'])} x {int(s['step_y_px'])} px")
        st.caption(
            f"Brick body comes from the blue reference brick ({REF_W_MM}×{REF_H_MM} mm). "
            f"Mortar gap = {int(s['mortar_x_px'])} x {int(s['mortar_y_px'])} px · bond = {s['bond_pattern']} · "
            "adjust bond, mortar and grid offset in the sidebar (›)."
        )
        st.pyplot(est_fig, clear_figure=True)
        with st.expander("Grid tables"):
            st.dataframe(summary, hide_index=True, width="stretch")
            st.dataframe(grid, hide_index=True, width="stretch")
        st.markdown("#### Local Mortar Rhythm")
        try:
            rhythm_preview, rhythm_fig, rhythm_table, _, _, course_h = core.estimate_mortar_rhythm(
                img, [damage_mask, brick_mask], 0, 1, reference_bboxes=None,
            )
            st.image(rhythm_preview, caption=f"Detected horizontal mortar rhythm | course height = {course_h}px", width="stretch")
            st.pyplot(rhythm_fig, clear_figure=True)
            with st.expander("Rhythm table"):
                st.dataframe(rhythm_table, hide_index=True, width="stretch")
        except Exception as err:
            st.info(f"Mortar rhythm not detected in this photo ({err})")
plt.close("all")

# 04 Compare ---------------------------------------------------------------
preview = schedule = row = None
choice = ""
piece_counts = {}
with tab_compare:
    st.markdown('<div class="mx-phase ph3"><span class="pill">3 PLAN</span><span class="hint">เทียบวัสดุซ่อมและภาพผลซ่อม</span></div>', unsafe_allow_html=True)
    st.subheader("Material recommendation and infill")
    if not ready:
        st.info(NEED_TAPS)
    else:
        labels = ranking["label"].astype(str).tolist()
        choice = st.selectbox("Repair material", labels, index=0, key="material_choice")
        row = ranking[ranking["label"].astype(str) == choice].iloc[0]
        with st.spinner("Rendering repair…"):
            preview, schedule, layout = render_repair(img, damage_mask, brick_mask, grid, row, vis)
        full_tiles = int((schedule["module_type"] == "full_tile").sum()) if not schedule.empty else 0
        cut_tiles = int((schedule["module_type"] == "cut_tile").sum()) if not schedule.empty else 0
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Full tiles", full_tiles)
        t2.metric("Cut tiles", cut_tiles)
        t3.metric("Total pieces", int(len(schedule)))
        t4.metric("Grid mode", layout)
        st.image(preview, caption=f"{choice} | Full = {full_tiles} | Cut = {cut_tiles} | Total = {int(len(schedule))}", width="stretch")
        with st.expander("Material quantity schedule"):
            st.dataframe(schedule, hide_index=True, width="stretch")
        st.markdown("#### Material size fit")
        st.caption("Size fit = how well each unit size and course height match the reference brick (geometry only).")
        st.dataframe(
            ranking[["rank", "label", "width_mm", "height_mm", "compatibility_score"]].rename(
                columns={"rank": "#", "label": "Material", "width_mm": "W mm", "height_mm": "H mm",
                         "compatibility_score": "Size fit"}
            ),
            hide_index=True, width="stretch",
        )
        st.markdown("#### วัสดุทางเลือก · All material repair scenarios")
        gal_style_label = st.radio(
            "Gallery style", ["Auto (units laid, patches smooth)"] + list(VIS_STYLES)[::-1], index=0, horizontal=True,
            key="gallery_style",
        )
        gal_auto = gal_style_label.startswith("Auto")
        gal_vis = {**vis, "style": VIS_STYLES.get(gal_style_label, "Quantity grid drawing")}
        sheet_items = []
        with st.spinner("Rendering all materials…"):
            for _, r in ranking.iterrows():
                if gal_auto:
                    patch = str(r.get("mode", "")) == "procedural_fill"
                    rv = {**vis, "style": "Smooth repair scenario" if patch else "Quantity grid drawing",
                          "show_grid": False, "blend": "Feather + color match" if patch else vis.get("blend")}
                else:
                    rv = gal_vis
                p_img, p_sch, _ = render_repair(img, damage_mask, brick_mask, grid, r, rv)
                piece_counts[str(r["material_key"])] = int(len(p_sch))
                sheet_items.append((f"{int(r['rank'])}. {r['label']}", p_img))
        gcols = st.columns(2)
        for i, (cap, p_img) in enumerate(sheet_items):
            gcols[i % 2].image(p_img, caption=cap, width="stretch")
        contact_sheet = core.make_contact_sheet(sheet_items, cols=2, thumb_w=720)
        st.download_button(
            "Download contact sheet (PNG)", png_bytes(contact_sheet),
            "all_material_repair_scenarios_contact_sheet.png", "image/png",
        )

# 05 Report ----------------------------------------------------------------
with tab_report:
    st.markdown('<div class="mx-phase ph4"><span class="pill">4 REPORT</span><span class="hint">ดาวน์โหลดผล BOQ ราคากลาง CAD/BIM และตรวจกฎหมาย</span></div>', unsafe_allow_html=True)
    st.subheader("Export evidence")
    if not ready or preview is None:
        st.info(NEED_TAPS)
    else:
        stem = f"match_{img_key[:8]}"
        r1, r2 = st.columns(2)
        r1.image(overlay, caption="Selection (red = damage, blue = reference brick)", width="stretch")
        r2.image(preview, caption=f"Repair scenario · {choice}", width="stretch")
        e1, e2, e3 = st.columns(3)
        e1.download_button("Repair image (PNG)", png_bytes(preview), f"{stem}_{row['material_key']}_repair.png", "image/png")
        e2.download_button("Selection image (PNG)", png_bytes(overlay), f"{stem}_selection.png", "image/png")
        e3.download_button("Brick estimate (CSV)", summary.to_csv(index=False).encode("utf-8-sig"), f"{stem}_brick_estimate.csv", "text/csv")
        e4, e5 = st.columns(2)
        e4.download_button("Module schedule (CSV)", schedule.to_csv(index=False).encode("utf-8-sig"), f"{stem}_{row['material_key']}_module_schedule.csv", "text/csv")
        e5.download_button("Material ranking (CSV)", ranking.to_csv(index=False).encode("utf-8-sig"), f"{stem}_material_ranking.csv", "text/csv")
        st.caption("Ranking is a design aid, not an approval decision.")

        st.markdown("#### CAD / BIM export")
        mm_xy = (REF_W_MM / max(1e-6, float(s["brick_width_px"])), REF_H_MM / max(1e-6, float(s["brick_height_px"])))
        h_img = damage_mask.shape[0]
        ys_, xs_ = np.where(brick_mask > 0)
        ref_box = (int(xs_.min()), int(ys_.min()), int(xs_.max()), int(ys_.max())) if len(xs_) else None
        c1, c2, c3 = st.columns([1, 1, 1])
        depth_mm = c3.number_input("Wall unit depth (mm)", 20, 400, 100, 10, help="Extrusion depth of each repair unit in the IFC model")
        c1.download_button("CAD drawing (DXF)", export_cad.to_dxf(grid, damage_mask, mm_xy, h_img, row["label"], ref_box),
                           f"{stem}_repair_plan.dxf", "application/dxf",
                           help="AutoCAD / Rhino. Layers: damage outline, repair bricks with IDs, reference brick. Units: mm.")
        c2.download_button("BIM model (IFC)", export_cad.to_ifc(grid, mm_xy, h_img, float(depth_mm), row["label"]),
                           f"{stem}_repair_plan.ifc", "application/x-step",
                           help="IFC4 — opens in Revit (Insert → Link IFC / Open IFC), ArchiCAD and BIM viewers.")
        st.caption("DXF: elevation drawing in mm. IFC: each repair unit as a BIM object with ID, size, material and overlap ratio "
                   "(Revit imports IFC; native .rvt is not an open format).")

        st.markdown("### BOQ ประมาณราคากลาง (แบบ ปร.4 / ปร.5)")
        st.caption(PRICE_NOTE + " · Factor F: กรมบัญชีกลาง ว481 (ล่วงหน้า 0%, ประกันผลงาน 0%, ดอกเบี้ย 6%, VAT 7%)")
        b1, b2, b3 = st.columns(3)
        waste_pct = b1.number_input("เผื่อเสีย %", 0.0, 50.0, 5.0, 1.0)
        mortar_bags = b2.number_input("ปูนก่อ ถุง/ตร.ม. (สมมติฐาน)", 0.0, 2.0, MORTAR_BAGS_PER_M2, 0.05)
        vat_mode = b3.radio("Factor F", ["รวม VAT", "ไม่รวม VAT"], horizontal=True)
        with_vat = vat_mode == "รวม VAT"
        boq_area = float((damage_mask > 0).sum()) / (
            max(1e-6, float(s["brick_width_px"]) / REF_W_MM) * max(1e-6, float(s["brick_height_px"]) / REF_H_MM)
        ) / 1_000_000.0

        with st.expander("ราคาวัสดุต่อหน่วย (แก้ไขได้ ใช้กับทุกวัสดุ)", expanded=False):
            import pandas as pd
            price_rows = []
            for _, r in ranking.iterrows():
                pr, src = material_price_for(r)
                unit = "ตร.ม." if str(r.get("mode", "")) == "procedural_fill" else "ก้อน/แผ่น"
                price_rows.append({"material_key": r["material_key"], "วัสดุ": r["label"], "หน่วย": unit,
                                   "ราคา/หน่วย (บาท)": pr, "แหล่ง": src})
            edited_prices = st.data_editor(
                pd.DataFrame(price_rows), hide_index=True, width="stretch", key="price_editor",
                disabled=["material_key", "วัสดุ", "หน่วย", "แหล่ง"], column_config={"material_key": None},
            )
            cp = st.session_state.setdefault("custom_prices", {})
            for _, pr_row in edited_prices.iterrows():
                k = pr_row["material_key"]
                default, _ = material_price_for({"material_key": k}, use_custom=False)
                val = float(pr_row["ราคา/หน่วย (บาท)"] or 0)
                if val != float(default) or k.startswith("user_"):
                    cp[k] = val
                else:
                    cp.pop(k, None)

        # ปร.4 for the selected material
        st.markdown(f"#### ปร.4 · {choice}")
        boq_df = build_boq(row, int(len(schedule)), boq_area, float(waste_pct), float(mortar_bags))
        boq_df = st.data_editor(
            boq_df, hide_index=True, width="stretch", key=f"boq_{row['material_key']}",
            disabled=["ลำดับ", "รายการ", "หน่วย", "หมายเหตุ"],
            column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["จำนวน", "ค่าวัสดุ/หน่วย", "ค่าแรง/หน่วย"]},
        )
        boq_full = boq_amounts(boq_df)
        direct = float(boq_full["รวมวัสดุ+แรงงาน (บาท)"].sum())
        ff = factor_f(direct, with_vat)
        st.dataframe(
            boq_full[["ลำดับ", "รายการ", "จำนวน", "หน่วย", "ค่าวัสดุ/หน่วย", "ค่าวัสดุ (บาท)",
                      "ค่าแรง/หน่วย", "ค่าแรงงาน (บาท)", "รวมวัสดุ+แรงงาน (บาท)", "หมายเหตุ"]],
            hide_index=True, width="stretch",
        )
        # ปร.5 summary
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("ค่าวัสดุ", f"฿{boq_full['ค่าวัสดุ (บาท)'].sum():,.2f}")
        q2.metric("ค่าแรงงาน", f"฿{boq_full['ค่าแรงงาน (บาท)'].sum():,.2f}")
        q3.metric("ค่างานต้นทุน × Factor F", f"{ff:.4f}")
        q4.metric("ราคากลาง (ปร.5)", f"฿{direct * ff:,.2f}")
        sel_kg, sel_miss = boq_carbon(boq_full)
        c1x, c2x = st.columns([1, 3])
        c1x.metric("คาร์บอนแฝงของวัสดุซ่อม", f"{sel_kg:,.2f} kgCO₂e" if sel_kg > 0 else "— ไม่มีค่า EF",
                   help="Embodied Carbon from Repair Material Production = ปริมาณวัสดุซ่อม × Emission Factor (EF) "
                        "จากคาร์บอนฟุตพริ้นท์ผลิตภัณฑ์ อบก. ขอบเขต B2B")
        c1x.caption("ต่องานซ่อม · ขอบเขต: การผลิตวัสดุ (A1–A3)")
        if sel_miss:
            c2x.caption("ยังไม่มีค่า EF ของ อบก. สำหรับ: " + ", ".join(sel_miss) + " — จึงยังไม่นับรวม")
        if (boq_full["หมายเหตุ"] == "สืบราคา").any():
            st.warning("มีรายการที่ยังไม่มีราคากลาง (สืบราคา) — กรอกราคาที่สืบได้ในตารางด้านบน")
        st.download_button("ปร.4 / ปร.5 (CSV)", pd.concat([
            boq_full,
            pd.DataFrame([{"รายการ": "รวมค่างานต้นทุน", "รวมวัสดุ+แรงงาน (บาท)": direct},
                          {"รายการ": f"Factor F ({vat_mode})", "รวมวัสดุ+แรงงาน (บาท)": ff},
                          {"รายการ": "ราคากลาง", "รวมวัสดุ+แรงงาน (บาท)": direct * ff}]),
        ]).to_csv(index=False).encode("utf-8-sig"), f"{stem}_{row['material_key']}_BOQ.csv", "text/csv")

        # Compare all materials
        st.markdown("#### เปรียบเทียบ BOQ วัสดุทางเลือก (Alternative materials)")
        comp = []
        for _, r in ranking.iterrows():
            key = str(r["material_key"])
            pcs = piece_counts.get(key)
            if pcs is None:
                _, sch_r, _ = render_repair(img, damage_mask, brick_mask, grid, r, vis)
                pcs = int(len(sch_r))
            bd = boq_amounts(build_boq(r, pcs, boq_area, float(waste_pct), float(mortar_bags)))
            d = float(bd["รวมวัสดุ+แรงงาน (บาท)"].sum())
            f = factor_f(d, with_vat)
            missing = (bd["หมายเหตุ"] == "สืบราคา").any()
            ckg, cmiss = boq_carbon(bd)
            comp.append({
                "อันดับ": int(r["rank"]), "วัสดุ": r["label"], "Size fit": float(r["compatibility_score"]),
                "จำนวนชิ้น": "งานฉาบซ่อม" if str(r.get("mode", "")) == "procedural_fill" else str(pcs), "ค่าวัสดุ": round(float(bd["ค่าวัสดุ (บาท)"].sum()), 2),
                "ค่าแรงงาน": round(float(bd["ค่าแรงงาน (บาท)"].sum()), 2), "ค่างานต้นทุน": round(d, 2),
                "Factor F": round(f, 4), "ราคากลาง": round(d * f, 2),
                "สถานะราคา": "⚠️ สืบราคา" if missing else "✓ ครบ",
                "คาร์บอนแฝงของวัสดุซ่อม (kgCO₂e)": (f"{ckg:,.2f}" + (" (นับเฉพาะส่วนที่มี EF)" if cmiss else "")) if ckg > 0 else "— ไม่มีค่า EF",
                "ข้อมูล EF": ("✓ ครบ" if not cmiss else "บางส่วน · ไม่มีค่า EF: " + ", ".join(cmiss)) if ckg > 0
                                 else "ไม่มีค่า EF: " + ", ".join(cmiss),
            })
        comp_df = pd.DataFrame(comp)
        st.dataframe(comp_df, hide_index=True, width="stretch",
                     column_config={"Size fit": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                                    "ราคากลาง": st.column_config.NumberColumn(format="฿%.2f")})
        complete = comp_df[comp_df["สถานะราคา"] == "✓ ครบ"]
        if len(complete):
            st.bar_chart(complete.set_index("วัสดุ")["ราคากลาง"], horizontal=True, y_label="ราคากลาง (บาท)")
        st.download_button("BOQ comparison (CSV)", comp_df.to_csv(index=False).encode("utf-8-sig"),
                           f"{stem}_BOQ_comparison.csv", "text/csv")
        st.caption("ประมาณราคาเบื้องต้นสำหรับวางแผน ยังไม่รวมค่าสกัด/รื้อส่วนเสียหาย ค่านั่งร้าน และค่าขนส่ง · Preliminary estimate only.")
        st.caption("คาร์บอนแฝงของวัสดุซ่อม (kgCO₂e ต่องานซ่อม) · ขอบเขต: การผลิตวัสดุ (A1–A3) = ปริมาณวัสดุ × EF · "
                   "EF จากคาร์บอนฟุตพริ้นท์ผลิตภัณฑ์ อบก. ขอบเขต B2B (cradle-to-gate) ที่ใบรับรองยังไม่หมดอายุ: "
                   + " · ".join(v[1] for v in TGO_CF.values())
                   + " · อิฐมอญ ปูนขาว และปูนก่ออิฐมวลเบา ยังไม่พบค่า B2B ใน อบก. จึงไม่นับรวม")

        # Law screening ------------------------------------------------------
        try:
            st.markdown("### ตรวจกฎหมายเบื้องต้น · กฎกระทรวง ฉบับที่ 11 (พ.ศ. 2528)")
            st.caption("การกระทำที่ไม่ถือเป็นการดัดแปลงอาคาร (พ.ร.บ.ควบคุมอาคาร พ.ศ. 2522; แก้ไขโดยฉบับที่ 65/2558 และ 72/2568) · "
                       "เครื่องมือคัดกรองเบื้องต้น ไม่ใช่การรับรองทางกฎหมายหรือวิศวกรรม")
            px_mm_x = max(1e-6, float(s["brick_width_px"]) / REF_W_MM)
            px_mm_y = max(1e-6, float(s["brick_height_px"]) / REF_H_MM)
            photo_area_m2 = img.shape[0] * img.shape[1] / (px_mm_x * px_mm_y) / 1_000_000.0
            l1, l2, l3 = st.columns(3)
            wall_area = l1.number_input("พื้นที่ผนังทั้งแผง (ตร.ม.)", 0.01, 10000.0, round(max(0.01, photo_area_m2), 2), 0.1,
                                        help="ค่าเริ่มต้น = พื้นที่ในภาพถ่าย (จากขนาดอิฐอ้างอิง) แก้เป็นพื้นที่ผนังจริงได้")
            if WALL_TYPE == "brick":
                role = l2.radio("บทบาทผนัง", ["ไม่รับน้ำหนัก (ผนังก่อในโครง)", "รับน้ำหนัก (อิฐก่อรับน้ำหนัก)"], key="law_role")
                structural = role.startswith("รับ")
            else:
                l2.markdown("บทบาท: **วัสดุปิดผิว (ไม่เป็นโครงสร้าง)**")
                structural = False
            reuse = l3.toggle("เปลี่ยนการใช้อาคาร (adaptive reuse)", key="law_reuse")
            rep_override = st.number_input(
                "พื้นที่ซ่อม (ตร.ม.) — 0 = ใช้ค่าจากภาพ", 0.0, 10000.0, 0.0, 0.01, key="law_repair_area",
                help=f"ค่าจากพื้นที่ที่แตะในภาพ = {boq_area:.3f} ตร.ม. กรอกค่าจากการสำรวจจริงเพื่อแทนที่ได้")
            law_area = float(rep_override) if rep_override > 0 else boq_area
            repair_pct = 100.0 * law_area / max(1e-6, wall_area)
            k1, k2 = st.columns(2)
            k1.metric("พื้นที่ซ่อม", f"{law_area:.3f} ตร.ม.", help="จากการกรอก" if rep_override > 0 else "จากภาพ")
            k2.metric("สัดส่วนพื้นที่ซ่อมต่อผนัง", f"{repair_pct:.2f}%")

            with st.expander("ความหนาแน่นวัสดุ (kg/m³, แก้ไขได้)", expanded=False):
                dens_df = st.data_editor(
                    pd.DataFrame([{"material_key": str(r["material_key"]), "วัสดุ": r["label"],
                                   "kg/m³": float(law_check.DENSITY.get(str(r["material_key"]), 1800))} for _, r in ranking.iterrows()
                                  if str(r["material_key"]) != "original_brick_reference"]),
                    hide_index=True, width="stretch", key="density_editor",
                    disabled=["material_key", "วัสดุ"], column_config={"material_key": None},
                )
                rho_old = st.number_input(
                    "ความหนาแน่นวัสดุผนังเดิม (kg/m³)", 100.0, 4000.0,
                    float(law_check.DENSITY["thai_clay_brick"] if WALL_TYPE == "brick" else 2300), 50.0,
                )
            rho = dict(zip(dens_df["material_key"], dens_df["kg/m³"]))
            rho["original_brick_reference"] = float(rho_old)  # same material as the existing wall
            law_rows = []
            for _, r in ranking.iterrows():
                key = str(r["material_key"])
                status, clause, note, dpct = law_check.screen(key, WALL_TYPE, structural, float(rho.get(key, 1800)), float(rho_old),
                                                              law_area, float(wall_area))
                law_rows.append({"อันดับ": int(r["rank"]), "วัสดุ": r["label"], "น้ำหนักเปลี่ยน %": round(dpct, 2),
                                 "ข้อกฎหมาย": clause, "ผล": "✓ ผ่านการคัดกรองเบื้องต้น" if status == "ok" else "⚠️ ต้องขออนุญาต",
                                 "หมายเหตุ": note})
            law_df = pd.DataFrame(law_rows)
            sel = law_df[law_df["วัสดุ"] == row["label"]]
            if len(sel):
                msg = f"**{choice}** · {sel.iloc[0]['ข้อกฎหมาย']} — {sel.iloc[0]['หมายเหตุ']}"
                (st.success if sel.iloc[0]["ผล"].startswith("✓") else st.warning)(msg)
            st.dataframe(law_df, hide_index=True, width="stretch")
            if structural:
                st.info("ข้อ 2: การรื้อผนังที่เป็นโครงสร้างของอาคารถือเป็นการรื้อถอนอาคาร — ปรึกษาวิศวกรก่อนสกัดส่วนเสียหาย")
            if reuse:
                for n in law_check.REUSE_NOTES:
                    st.info(n)
            st.download_button("Law screening (CSV)", law_df.to_csv(index=False).encode("utf-8-sig"),
                               f"{stem}_law_screening.csv", "text/csv")
            st.caption("น้ำหนักเปลี่ยน % เทียบกับน้ำหนักผนังทั้งแผงเดิม (ความหนาเท่าเดิม) — เป็นค่าประมาณแบบระวังไว้ก่อน "
                       "เพราะโครงสร้างที่รับผนังรับน้ำหนักมากกว่าแผงผนังนี้")
        except Exception as law_err:  # never break the report
            st.info(f"Law screening unavailable: {law_err}")

# AR Preview ---------------------------------------------------------------
with tab_ar:
    st.markdown('<div class="mx-phase ph4"><span class="pill">4 REPORT</span><span class="hint">ส่องผนังจริงด้วยกล้องเพื่อดูผลซ่อม</span></div>', unsafe_allow_html=True)
    st.subheader("AR Preview")
    if not ready or preview is None:
        st.info(NEED_TAPS)
    else:
        st.caption("หันกล้องหลังไปที่ผนังเดิม แล้วอนุญาตให้ใช้กล้อง · Point the rear camera at the same wall and allow camera access.")
        if st.toggle("เปิด AR (Open AR)", key=f"ar_{img_key}"):
            px_per_mm_x = max(1e-6, float(s["brick_width_px"]) / REF_W_MM)
            px_per_mm_y = max(1e-6, float(s["brick_height_px"]) / REF_H_MM)
            hx0, hy0, hx1, hy1 = core.mask_bbox(damage_mask, image_shape=img.shape)
            surface_w = max(100, int(round((hx1 - hx0 + 1) / px_per_mm_x)))
            surface_h = max(100, int(round((hy1 - hy0 + 1) / px_per_mm_y)))
            ar_overlay = core.build_ar_result_overlay(preview, damage_mask, 9)
            ref_crop, overlay_crop, _ = core.crop_ar_tracking_target(img, ar_overlay, damage_mask, padding_ratio=0.35)
            ar_html = core.build_safari_ar_preview_html(
                choice, str(row.get("resolved_texture", "")), float(row["width_mm"]), float(row["height_mm"]),
                float(surface_w), float(surface_h), 0.0,
                reference_image=ref_crop, result_overlay=overlay_crop,
            )
            if hasattr(st, "iframe"):
                st.iframe(ar_html, height=780)
            else:
                components.html(ar_html, height=780, scrolling=False)

# 04b Adaptive reuse -----------------------------------------------------------
with tab_adapt:
    st.markdown('<div class="mx-phase ph3"><span class="pill">3 PLAN</span><span class="hint">วาดกรอบเพื่อเปลี่ยนบางส่วนของผนัง — กฎหมายและคาร์บอน</span></div>', unsafe_allow_html=True)
    st.subheader("Adaptive reuse · เปลี่ยนบางส่วนของผนังเป็นวัสดุอื่น")
    st.caption("แตะให้ AI (SAM) หาขอบเขต หรือวาดกรอบบนผนัง (แตะ 2 มุม) แล้วเลือกวัสดุ เช่น กระจก หรือไม้ — ดูสัดส่วน น้ำหนัก กฎกระทรวงฉบับที่ 11 "
               "และคาร์บอนแฝงของวัสดุ (EF จาก อบก.) · เครื่องมือคัดกรองเบื้องต้น ไม่ใช่การรับรองทางกฎหมายหรือวิศวกรรม")
    if not ready or preview is None:
        st.info(NEED_TAPS)
    else:
        try:
            import pandas as pd
            rk, pk = f"adapt_regions_{img_key}", f"adapt_p0_{img_key}"
            regions = st.session_state.setdefault(rk, [])
            mm_xy = (REF_W_MM / max(1e-6, float(s["brick_width_px"])), REF_H_MM / max(1e-6, float(s["brick_height_px"])))
            labels = [v[0] for k, v in adaptive.MATERIALS.items() if k != "keep"]
            vk = f"adapt_ver_{img_key}"
            st.session_state.setdefault(vk, 0)
            sel_options = [f"R{i}" for i in range(1, len(regions) + 1)]

            def _apply_material():
                # the material dropdown changes the selected box (and is used for the next box)
                k = adaptive.LABEL_TO_KEY[st.session_state["adapt_next"]]
                tgt = st.session_state.get(f"adapt_sel_{len(regions)}")
                if regions:
                    i = sel_options.index(tgt) if tgt in sel_options else len(regions) - 1
                    regions[i]["key"], regions[i]["thk"] = k, adaptive.MATERIALS[k][2]
                    st.session_state[vk] += 1

            def _apply_old():
                k = adaptive.OLD_LABEL_TO_KEY[st.session_state["adapt_old"]]
                tgt = st.session_state.get(f"adapt_sel_{len(regions)}")
                if regions:
                    i = sel_options.index(tgt) if tgt in sel_options else len(regions) - 1
                    regions[i]["old"] = k
                    if k == "custom":
                        regions[i]["old_thk"] = float(st.session_state.get("adapt_old_thk", 100.0))
                        regions[i]["old_rho"] = float(st.session_state.get("adapt_old_rho", 1700.0))
                    st.session_state[vk] += 1

            a0, a1, a4, a2, a3 = st.columns([0.8, 1.7, 1.5, 0.8, 0.8])
            if regions:
                a0.selectbox("กรอบที่เลือก", sel_options, index=len(sel_options) - 1, key=f"adapt_sel_{len(regions)}")
            else:
                a0.selectbox("กรอบที่เลือก", ["—"], disabled=True, key="adapt_sel_none")
            next_label = a1.selectbox("วัสดุ (ของกรอบที่เลือก และกรอบถัดไป)", labels, index=1, key="adapt_next",
                                      on_change=_apply_material)
            a4.selectbox("วัสดุเดิมในกรอบ (ตอนนี้เป็นอะไร)", [v[0] for v in adaptive.OLD.values()], key="adapt_old",
                         on_change=_apply_old, help="เช่น ช่องหน้าต่างที่ปิดด้วยแผ่นไม้ — น้ำหนักเดิมจะคิดจากวัสดุนี้แทนอิฐ")
            if adaptive.OLD_LABEL_TO_KEY.get(st.session_state.get("adapt_old")) == "custom":
                c1_, c2_, _ = st.columns([1, 1, 2])
                cthk = c1_.number_input("ความหนาวัสดุเดิม (มม.)", 1.0, 1000.0, 100.0, 5.0, key="adapt_old_thk")
                crho = c2_.number_input("ความหนาแน่นวัสดุเดิม (kg/m³)", 0.0, 4000.0, 1700.0, 50.0, key="adapt_old_rho")
                if regions:
                    tgt_ = st.session_state.get(f"adapt_sel_{len(regions)}")
                    i_ = sel_options.index(tgt_) if tgt_ in sel_options else len(regions) - 1
                    if regions[i_].get("old") == "custom":
                        regions[i_]["old_thk"], regions[i_]["old_rho"] = float(cthk), float(crho)
            if a2.button("ลบกรอบล่าสุด", width="stretch") and regions:
                regions.pop(); st.session_state.pop(pk, None)
            if a3.button("ล้างทั้งหมด", width="stretch"):
                regions.clear(); st.session_state.pop(pk, None)
            st.markdown(" ".join(
                f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:14px;font-size:.82rem;color:#4b5158">'
                f'<span style="width:14px;height:14px;border-radius:3px;background:rgb{adaptive.COLOR[k]}"></span>{adaptive.MATERIALS[k][0]}</span>'
                for k in adaptive.COLOR), unsafe_allow_html=True)
            use_sam = st.radio("วิธีเลือกพื้นที่", ["🪄 แตะ 1 ครั้ง ให้ AI (SAM) หาขอบเขต", "▭ วาดกรอบเอง (แตะ 2 มุม)"],
                               horizontal=True, key="adapt_mode").startswith("🪄")
            if use_sam:
                st.session_state.pop(pk, None)
            p0 = st.session_state.get(pk)
            if use_sam:
                st.markdown("🪄 **แตะกลางส่วนที่ต้องการเปลี่ยน** (เช่น แผ่นไม้ปิดช่อง) — AI หาขอบเขตให้ · "
                            "ถ้าไม่ตรง กด ↻ หรือเปลี่ยนไปวาดกรอบเอง")
                last = regions[-1] if regions else None
                if last is not None and last.get("sam_opts") and st.button("↻ เปลี่ยนขอบเขต AI (กรอบล่าสุด)"):
                    last["sam_i"] = (last.get("sam_i", 0) + 1) % len(last["sam_opts"])
                    m_ = last["sam_opts"][last["sam_i"]]
                    ys_, xs_ = np.where(m_ > 0)
                    last.update({"x0": float(xs_.min()), "y0": float(ys_.min()), "x1": float(xs_.max() + 1), "y1": float(ys_.max() + 1),
                                 "fill": float((m_ > 0).sum()) / max(1.0, float((xs_.max() + 1 - xs_.min()) * (ys_.max() + 1 - ys_.min()))),
                                 "mask": m_})
                    st.session_state[vk] += 1
                    st.rerun()
            else:
                st.markdown("**แตะมุมที่ 1** แล้ว **แตะมุมที่ 2** ของพื้นที่ที่ต้องการเปลี่ยน" if p0 is None
                            else "🟡 **แตะมุมตรงข้าม** เพื่อปิดกรอบ")
            view = adaptive.render(img, regions)
            if p0 is not None:
                cv2.circle(view, (int(p0[0]), int(p0[1])), max(6, img.shape[1] // 120), (255, 196, 0), -1)
            clk = streamlit_image_coordinates(view, width="stretch", key=f"adapt_tap_{img_key}_{len(regions)}_{p0 is not None}_{'-'.join(r['key'][:3] for r in regions)}_{st.session_state[vk]}")
            if clk and clk != st.session_state.get("adapt_last"):
                st.session_state["adapt_last"] = clk
                sx = img.shape[1] / float(clk.get("width") or img.shape[1])
                sy = img.shape[0] / float(clk.get("height") or img.shape[0])
                pt = (float(clk["x"]) * sx, float(clk["y"]) * sy)
                if use_sam:
                    ms, sc = predict_masks(emb, [pt])
                    cand = [i for i in sorted(range(len(ms)), key=lambda i: -sc[i]) if 0.002 <= float((ms[i] > 0).mean()) <= 0.6]
                    opts = [ms[i] for i in cand] or [ms[int(np.argmax(sc))]]
                    m_ = opts[0]
                    ys_, xs_ = np.where(m_ > 0)
                    if len(xs_):
                        key = adaptive.LABEL_TO_KEY[next_label]
                        bw_, bh_ = float(xs_.max() + 1 - xs_.min()), float(ys_.max() + 1 - ys_.min())
                        regions.append({"x0": float(xs_.min()), "y0": float(ys_.min()), "x1": float(xs_.max() + 1), "y1": float(ys_.max() + 1),
                                        "fill": float((m_ > 0).sum()) / max(1.0, bw_ * bh_), "mask": m_, "sam_opts": opts, "sam_i": 0,
                                        "key": key, "thk": adaptive.MATERIALS[key][2],
                                        "old": adaptive.OLD_LABEL_TO_KEY.get(st.session_state.get("adapt_old"), "wall"),
                                        "old_thk": float(st.session_state.get("adapt_old_thk", 100.0)),
                                        "old_rho": float(st.session_state.get("adapt_old_rho", 1700.0))})
                elif p0 is None:
                    st.session_state[pk] = pt
                else:
                    key = adaptive.LABEL_TO_KEY[next_label]
                    regions.append({"x0": p0[0], "y0": p0[1], "x1": pt[0], "y1": pt[1], "key": key,
                                    "thk": adaptive.MATERIALS[key][2],
                                    "old": adaptive.OLD_LABEL_TO_KEY.get(st.session_state.get("adapt_old"), "wall"),
                                    "old_thk": float(st.session_state.get("adapt_old_thk", 100.0)),
                                    "old_rho": float(st.session_state.get("adapt_old_rho", 1700.0))})
                    st.session_state.pop(pk, None)
                st.rerun()

            photo_area = img.shape[0] * img.shape[1] * mm_xy[0] * mm_xy[1] / 1e6
            w1, w2, w3, w4 = st.columns(4)
            wall = {"area_m2": w1.number_input("พื้นที่ผนังทั้งแผง (ตร.ม.)", 0.01, 10000.0, round(max(0.01, photo_area), 2), 0.1,
                                               key="adapt_wall_area", help="ค่าเริ่มต้น = พื้นที่ในภาพ แก้เป็นค่าจริงได้"),
                    "thk_mm": w2.number_input("ความหนาผนังเดิม (มม.)", 20.0, 1000.0, 100.0, 10.0, key="adapt_wall_thk"),
                    "rho": w3.number_input("ความหนาแน่นผนังเดิม (kg/m³)", 100.0, 4000.0, 1700.0, 50.0, key="adapt_wall_rho")}
            structural = w4.radio("บทบาทผนัง", ["ไม่รับน้ำหนัก", "รับน้ำหนัก"], key="adapt_role") == "รับน้ำหนัก"
            reuse = st.toggle("เปลี่ยนการใช้อาคาร (change of use)", value=True, key="adapt_reuse")

            if regions:
                ed = st.data_editor(
                    pd.DataFrame([{"พื้นที่": f"R{i}", "วัสดุใหม่": adaptive.MATERIALS[r["key"]][0],
                                   "ความหนา (มม.)": float(r.get("thk") or 0.0)} for i, r in enumerate(regions, 1)]),
                    hide_index=True, width="stretch", key=f"adapt_edit_{img_key}_{len(regions)}_{st.session_state[vk]}", disabled=["พื้นที่"],
                    column_config={"วัสดุใหม่": st.column_config.SelectboxColumn(
                        options=[v[0] for v in adaptive.MATERIALS.values()], required=True)},
                )
                for r, (_, e) in zip(regions, ed.iterrows()):
                    nk = adaptive.LABEL_TO_KEY.get(e["วัสดุใหม่"], r["key"])
                    if nk != r["key"]:
                        r["key"], r["thk"] = nk, adaptive.MATERIALS[nk][2]
                    else:
                        r["thk"] = float(e["ความหนา (มม.)"] or 0.0)
                rows = adaptive.region_rows(regions, mm_xy, wall)
                status, clause, note, d_pct, area_pct = adaptive.verdict(rows, wall, structural)
                co2 = [r["คาร์บอนแฝงของวัสดุซ่อม (kgCO₂e)"] for r in rows if r["_changed"]]
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("พื้นที่ที่เปลี่ยน (% ของผนัง)", f"{area_pct:.2f}%")
                m2.metric("น้ำหนักผนัง", ("ลดลง " if d_pct < 0 else "เพิ่มขึ้น ") + f"{abs(d_pct):.2f}%",
                          help="เทียบกับน้ำหนักผนังทั้งแผงเดิม · เกณฑ์ข้อ 1(2)–(3): เพิ่มขึ้นได้ไม่เกิน 10%")
                known = [c for c in co2 if c is not None]
                co2_txt = "ไม่มีค่าใน TGO" if co2 and not known else f"{sum(known):,.1f} kgCO₂e" + (" *" if None in co2 else "")
                m3.metric("คาร์บอนแฝงของวัสดุใหม่", co2_txt,
                          help="ขอบเขต: การผลิตวัสดุ (A1–A3) · ปริมาณวัสดุ × EF (อบก.) · ไม่รวมกรอบ/อุปกรณ์ยึด" + (" · บางวัสดุไม่มีค่า EF" if None in co2 else ""))
                m3.caption("ขอบเขต: การผลิตวัสดุ")
                if any(r.get("_key") in getattr(adaptive, "PROXY_EF", set()) for r in rows if r["_changed"]):
                    m3.caption("† ไม้อัด: ค่าประมาณจาก EPD ของไม้อัดเทียบเคียง (EAGON, ชิลี · GWP-fossil A1–A3) — ไม่ใช่ค่า อบก.")
                m4.metric("ข้อกฎหมาย", clause)
                (st.success if status == "ok" else st.warning)(note)
                if any(r["_opening"] for r in rows) and not structural:
                    st.caption("ช่องเปิดในผนังไม่รับน้ำหนัก: ควรมีทับหลัง/เสาเอ็นรอบช่องเปิดตามหลักการก่อสร้าง")
                if reuse:
                    for n in law_check.REUSE_NOTES[:2]:
                        st.info(n)
                show = pd.DataFrame(rows).drop(columns=["_changed", "_opening", "_area", "_old_is_wall", "_old_kg", "_key"])
                st.dataframe(show, hide_index=True, width="stretch")

                # BOQ + embodied carbon: every option for the selected box, side by side
                tgt = st.session_state.get(f"adapt_sel_{len(regions)}")
                bi = sel_options.index(tgt) if tgt in sel_options else len(regions) - 1
                st.markdown(f"#### เปรียบเทียบราคากลาง + คาร์บอน · กรอบ R{bi + 1}")
                cmp_rows = []
                for k, (lab, _rho, _t, _ef, _src) in adaptive.MATERIALS.items():
                    if k == "keep":
                        continue
                    alt = [dict(r) for r in regions]
                    alt[bi]["key"], alt[bi]["thk"] = k, adaptive.MATERIALS[k][2]
                    arows = adaptive.region_rows(alt, mm_xy, wall)
                    _, _, _, dp, _ = adaptive.verdict(arows, wall, structural)
                    area_b = arows[bi]["_area"]
                    direct, mid = adaptive.cost_of(k, area_b, 1.0)
                    ff = factor_f(direct) if direct else 1.3073
                    co2b = arows[bi]["คาร์บอนแฝงของวัสดุซ่อม (kgCO₂e)"]
                    cmp_rows.append({
                        "วัสดุ": lab, "ความหนา (มม.)": adaptive.MATERIALS[k][2],
                        "ราคากลาง (บาท)": None if direct is None else round(direct * ff, 2),
                        "คาร์บอนแฝงของวัสดุซ่อม (kgCO₂e)": co2b,
                        "น้ำหนักผนัง": ("ลดลง " if dp < 0 else "เพิ่มขึ้น ") + f"{abs(dp):.2f}%",
                        "เกณฑ์ ≤ +10%": "✓" if (dp <= adaptive.LIMIT_PCT and not structural) else "⚠️",
                        "แหล่งราคา": adaptive.COST.get(k, (None, None, ""))[2],
                        "แหล่งคาร์บอน": adaptive.MATERIALS[k][4],
                    })
                cmp_df = pd.DataFrame(cmp_rows).astype(object).where(lambda d: d.notna(), "— ไม่มีค่าอ้างอิง")
                cmp_df["ราคากลาง (บาท)"] = cmp_df["ราคากลาง (บาท)"].map(lambda v: f"฿{v:,.2f}" if isinstance(v, (int, float)) else v)
                st.dataframe(cmp_df, hide_index=True, width="stretch")
                st.caption("ราคากลาง = (ค่าวัสดุ + ค่าแรง) × Factor F (ไม่รวมกรอบ/วงกบ อุปกรณ์ยึด ค่ารื้อ และทับหลัง) · "
                           "ช่องว่าง = ยังไม่มีราคาหรือค่า EF อ้างอิงของไทย · คาร์บอนแฝงของวัสดุ ขอบเขต: การผลิตวัสดุ (A1–A3)")
                st.download_button("Cost + carbon comparison (CSV)", cmp_df.to_csv(index=False).encode("utf-8-sig"),
                                   f"match_{img_key[:8]}_cost_carbon.csv", "text/csv")
                d1, d2 = st.columns(2)
                d1.download_button("Adaptive reuse table (CSV)", show.to_csv(index=False).encode("utf-8-sig"),
                                   f"match_{img_key[:8]}_adaptive_reuse.csv", "text/csv")
                d2.download_button("Adaptive reuse image (PNG)", png_bytes(adaptive.render(img, regions)),
                                   f"match_{img_key[:8]}_adaptive_reuse.png", "image/png")
                st.caption("ค่าคาร์บอน: TGO Emission Factor (CFP), Thai National LCI Database (TIIS-MTEC-NSTDA) อัปเดต เม.ย. 2569 · "
                           "น้ำหนัก % เทียบผนังทั้งแผง (ระวังไว้ก่อน) · ไม่รวมน้ำหนักกรอบ วงกบ และอุปกรณ์ยึด")
            else:
                st.info("ยังไม่มีกรอบ — แตะ 2 มุมบนภาพเพื่อเริ่ม")
        except Exception as adapt_err:  # never break the app
            st.info(f"Adaptive reuse unavailable: {adapt_err}")
