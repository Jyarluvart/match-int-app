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

st.set_page_config(page_title="MATCH | Smart Repair Demo", page_icon="🧱", layout="centered")

import cv2  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from segment_anything import SamPredictor, sam_model_registry  # noqa: E402
from streamlit_image_coordinates import streamlit_image_coordinates  # noqa: E402

import match_core as core  # noqa: E402

torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))


def _patch_low_memory_attention():
    """Run SAM's image-encoder attention one head at a time.

    The 4 global-attention blocks of ViT-B build a 12 x 4096 x 4096 matrix (~800 MB).
    Looping over heads gives identical numbers with ~1/12 of that peak memory,
    which keeps the app under the cloud RAM limit.
    """
    from segment_anything.modeling import image_encoder as ie

    def forward(self, x):
        B, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.reshape(3, B * self.num_heads, H * W, -1).unbind(0)
        outs = []
        for i in range(q.shape[0]):
            qi, ki, vi = q[i:i + 1], k[i:i + 1], v[i:i + 1]
            attn = (qi * self.scale) @ ki.transpose(-2, -1)
            if self.use_rel_pos:
                attn = ie.add_decomposed_rel_pos(attn, qi, self.rel_pos_h, self.rel_pos_w, (H, W), (H, W))
            outs.append(attn.softmax(dim=-1) @ vi)
            del attn
        out = torch.cat(outs, dim=0)
        out = out.view(B, self.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
        return self.proj(out)

    ie.Attention.forward = forward


_patch_low_memory_attention()

APP_DIR = Path(__file__).resolve().parent
CKPT_PATH = APP_DIR / "weights" / "sam_vit_b_01ec64.pth"
CKPT_BYTES = 375_042_383
CKPT_URLS = [
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
]
MAX_SIDE = 1024           # every photo is resized to this before analysis
REF_W_MM, REF_H_MM = 200, 50  # reference brick size (same defaults as the workbench)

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

        path = hf_hub_download("ybelkada/segment-anything", "checkpoints/sam_vit_b_01ec64.pth")
        return Path(path)
    except Exception as err:
        errors.append(f"huggingface: {err}")
    raise RuntimeError("Could not download the SAM checkpoint:\n" + "\n".join(errors))


@st.cache_resource(show_spinner=False)
def load_sam():
    ckpt = ensure_checkpoint()
    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt))
    sam.to("cpu").eval()
    return sam


@st.cache_data(show_spinner=False)
def load_materials():
    return core.load_materials_table(core.DEFAULT_MATERIALS_CSV, core.DEFAULT_TEXTURE_DIR)


# ---------------------------------------------------------------- helpers
def prepare_image(raw_bytes):
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_bytes))).convert("RGB")
    pil.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return np.array(pil)


def compute_embedding(img):
    sam = load_sam()
    with model_lock():
        predictor = SamPredictor(sam)
        with torch.inference_mode():
            predictor.set_image(img)
        return {
            "features": predictor.features.detach().clone(),
            "original_size": predictor.original_size,
            "input_size": predictor.input_size,
        }


def predictor_from_embedding(emb):
    predictor = SamPredictor(load_sam())
    predictor.features = emb["features"]
    predictor.original_size = emb["original_size"]
    predictor.input_size = emb["input_size"]
    predictor.is_image_set = True
    return predictor


def predict_masks(emb, points):
    predictor = predictor_from_embedding(emb)
    coords = np.array(points, dtype=np.float32)
    labels = np.ones(len(points), dtype=np.int32)
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(point_coords=coords, point_labels=labels, multimask_output=True)
    return [(m.astype(np.uint8) * 255) for m in masks], [float(s) for s in scores]


def bbox_of(mask):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max(), ys.max()


def order_damage(masks, scores):
    return sorted(range(len(masks)), key=lambda i: scores[i], reverse=True)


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
    for key in ("damage_pts", "brick_pts", "damage_opts", "brick_opts"):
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
    ranking = core.compute_material_ranking(
        load_materials(), int(s["brick_width_px"]), int(s["brick_height_px"]), REF_W_MM, REF_H_MM,
    )
    return ranking[(ranking["width_mm"] > 0) & (ranking["height_mm"] > 0)].reset_index(drop=True)


def render_repair(img, damage_mask, brick_mask, grid, row, vis=None):
    vis = vis or {}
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


# ---------------------------------------------------------------- UI
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.2rem; padding-bottom: 3rem; max-width: 760px;}
    h1 {font-size: 2.2rem !important; margin-bottom: 0 !important;}
    .step {font-weight: 700; font-size: 1.05rem; margin: 0.6rem 0 0.2rem;}
    div.stButton > button {width: 100%; min-height: 46px; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("MATCH")
st.caption("AI-assisted building damage assessment and smart repair planning · ถ่ายภาพ → แตะจุดเสียหาย → ดูแผนซ่อม")

# 1. Photo ---------------------------------------------------------------
st.markdown('<div class="step">1 · ถ่ายภาพผนัง (Take a photo of the wall)</div>', unsafe_allow_html=True)
photo = st.file_uploader(
    "แตะเพื่อถ่ายภาพหรือเลือกรูป",
    type=["jpg", "jpeg", "png", "webp", "heic"],
    label_visibility="collapsed",
)
demo_path = Path(core.DEFAULT_IMAGE)
use_demo = False
if photo is None and demo_path.exists():
    use_demo = st.button("หรือใช้ภาพตัวอย่าง (Use demo wall)")
    if use_demo:
        st.session_state["use_demo"] = True
raw = None
if photo is not None:
    raw = photo.getvalue()
    st.session_state["use_demo"] = False
elif st.session_state.get("use_demo") and demo_path.exists():
    raw = demo_path.read_bytes()

if raw is None:
    st.info("บนมือถือ: แตะช่องด้านบน แล้วเลือก **ถ่ายภาพ / Take Photo** · On a phone, tap above and choose Take Photo.")
    st.stop()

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
        except Exception as err:
            st.error(f"Could not run SAM: {err}")
            st.stop()
        st.session_state["emb_time"] = time.time() - t0
emb = st.session_state["emb"]

# 2. Taps ----------------------------------------------------------------
st.session_state.setdefault("damage_pts", [])
st.session_state.setdefault("brick_pts", [])
st.session_state.setdefault("damage_choice", 0)
st.session_state.setdefault("brick_choice", 0)

mode = st.radio(
    "2 · แตะบนภาพ (Tap on the photo)",
    ["🔴 จุดที่เสียหาย (Damage)", "🔵 อิฐที่ดี 1 ก้อน (One good brick)"],
    horizontal=True,
    index=0 if not st.session_state["damage_pts"] else 1,
    key=f"mode_{img_key}_{len(st.session_state['damage_pts'])>0}",
)
tap_damage = mode.startswith("🔴")

damage_mask = brick_mask = None
if st.session_state["damage_pts"]:
    if "damage_opts" not in st.session_state:
        ms, sc = predict_masks(emb, st.session_state["damage_pts"])
        st.session_state["damage_opts"] = [ms[i] for i in order_damage(ms, sc)]
    opts = st.session_state["damage_opts"]
    damage_mask = opts[st.session_state["damage_choice"] % len(opts)]
if st.session_state["brick_pts"]:
    if "brick_opts" not in st.session_state:
        ms, sc = predict_masks(emb, st.session_state["brick_pts"][-1:])
        st.session_state["brick_opts"] = [ms[i] for i in order_brick(ms, sc)]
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
st.caption("แตะจุดเสียหายเพิ่มได้หลายจุดเพื่อขยายพื้นที่สีแดง · Tap more damage points to grow the red area.")

if damage_mask is None or brick_mask is None:
    st.info("🔴 แตะบริเวณที่เสียหาย แล้ว 🔵 แตะอิฐที่ยังดีอยู่ 1 ก้อน · Tap the damage, then one intact brick.")
    st.stop()

# 3. Result --------------------------------------------------------------
st.markdown('<div class="step">3 · ผลวิเคราะห์และแผนซ่อม (Result)</div>', unsafe_allow_html=True)

with st.expander("⚙️ ตั้งค่ากริดอิฐ (Brick grid settings)", expanded=False):
    g1, g2 = st.columns(2)
    bond = g1.selectbox("รูปแบบการก่อ (Bond pattern)", core.BOND_PATTERNS[:7], index=0)
    threshold = g2.slider("Overlap threshold", 0.10, 0.95, 0.50, 0.05)
    g3, g4 = st.columns(2)
    mortar_x = g3.slider("ร่องปูนแนวตั้ง (Mortar X ratio)", 0.0, 0.30, 0.08, 0.01)
    mortar_y = g4.slider("ร่องปูนแนวนอน (Mortar Y ratio)", 0.0, 0.50, 0.18, 0.01)
    g5, g6 = st.columns(2)
    offset_x = g5.slider("เลื่อนกริด X (px)", -100, 100, 0, 1)
    offset_y = g6.slider("เลื่อนกริด Y (px)", -60, 60, 0, 1)
est = {"bond": bond, "threshold": float(threshold), "mortar_x": float(mortar_x), "mortar_y": float(mortar_y),
       "offset_x": int(offset_x), "offset_y": int(offset_y)}

try:
    est_fig, summary, grid = run_estimate(img, damage_mask, brick_mask, est)
    s = summary.iloc[0]
    ranking = run_ranking(s)
except Exception as err:
    st.error(f"วิเคราะห์ไม่สำเร็จ ลองแตะใหม่ · Analysis failed, try tapping again. ({err})")
    st.stop()

px_per_mm_x = max(1e-6, float(s["brick_width_px"]) / REF_W_MM)
px_per_mm_y = max(1e-6, float(s["brick_height_px"]) / REF_H_MM)
area_m2 = float((damage_mask > 0).sum()) / (px_per_mm_x * px_per_mm_y) / 1_000_000.0
m1, m2, m3 = st.columns(3)
m1.metric("อิฐที่ต้องซ่อม (Bricks)", int(s["estimated_missing_bricks"]))
m2.metric("พื้นที่เสียหาย (Area)", f"{area_m2:.2f} m²")
m3.metric("ขนาดอิฐในภาพ", f"{int(s['brick_width_px'])}×{int(s['brick_height_px'])} px")

tab_grid, tab_infill, tab_rhythm, tab_rank, tab_export = st.tabs(
    ["กริดอิฐ (Grid)", "Infill วัสดุ", "จังหวะปูน (Rhythm)", "อันดับวัสดุ", "ส่งออก (Export)"]
)

with tab_grid:
    st.caption(
        f"Brick body from the blue brick · mortar {int(s['mortar_x_px'])}×{int(s['mortar_y_px'])} px · "
        f"module step {int(s['step_x_px'])}×{int(s['step_y_px'])} px · bond {s['bond_pattern']}"
    )
    st.pyplot(est_fig, clear_figure=True)
    with st.expander("ตารางกริด (Grid table)"):
        st.dataframe(summary, hide_index=True, width="stretch")
        st.dataframe(grid, hide_index=True, width="stretch")
plt.close("all")

with tab_infill:
    labels = ranking["label"].astype(str).tolist()
    choice = st.selectbox("วัสดุซ่อม (Repair material)", labels, index=0, key="material_choice")
    row = ranking[ranking["label"].astype(str) == choice].iloc[0]
    v1, v2 = st.columns(2)
    style_label = v1.radio("แบบภาพ (Style)", list(VIS_STYLES), index=0)
    layout_mode = v2.selectbox("Grid mode", GRID_MODES, index=0)
    with st.expander("ตั้งค่าเพิ่มเติม (More settings)"):
        w1, w2, w3 = st.columns(3)
        show_grid = w1.checkbox("Show grid lines", value=True)
        line = w2.selectbox("Line color", list(LINE_COLORS), index=0)
        show_boundary = w3.checkbox("Show boundary", value=False)
        w4, w5 = st.columns(2)
        texture_source = w4.selectbox("Texture source", TEXTURE_SOURCES, index=0)
        blend_mode = w5.selectbox("Blend mode", BLEND_MODES, index=0)
        w6, w7 = st.columns(2)
        full_threshold = w6.slider("Full tile coverage", 0.70, 1.00, 0.95, 0.01)
        feather = w7.slider("Feather px", 1, 25, 9, 1)
    vis = {"layout": layout_mode, "texture": texture_source, "blend": blend_mode, "style": VIS_STYLES[style_label],
           "full_threshold": float(full_threshold), "show_grid": bool(show_grid), "line": line,
           "feather": int(feather), "boundary": bool(show_boundary)}
    with st.spinner("กำลังสร้างภาพจำลองการซ่อม · Rendering repair…"):
        preview, schedule, layout = render_repair(img, damage_mask, brick_mask, grid, row, vis)
    full_tiles = int((schedule["module_type"] == "full_tile").sum()) if not schedule.empty else 0
    cut_tiles = int((schedule["module_type"] == "cut_tile").sum()) if not schedule.empty else 0
    t1, t2, t3 = st.columns(3)
    t1.metric("ชิ้นเต็ม (Full)", full_tiles)
    t2.metric("ชิ้นตัด (Cut)", cut_tiles)
    t3.metric("รวม (Total)", int(len(schedule)))
    st.image(preview, caption=f"{choice} · {layout}", width="stretch")
    with st.expander("ตารางวัสดุ (Module schedule)"):
        st.dataframe(schedule, hide_index=True, width="stretch")
    if st.checkbox("เทียบทุกวัสดุ (Compare all materials)", value=False):
        cols = st.columns(2)
        for i, (_, r) in enumerate(ranking.head(6).iterrows()):
            p, _, _ = render_repair(img, damage_mask, brick_mask, grid, r, vis)
            hx0, hy0, hx1, hy1 = core.mask_bbox(damage_mask, image_shape=img.shape)
            pad = max(40, int(0.4 * max(hx1 - hx0, hy1 - hy0)))
            crop = p[max(0, hy0 - pad):hy1 + pad, max(0, hx0 - pad):hx1 + pad]
            cols[i % 2].image(crop, caption=f"#{int(r['rank'])} {r['label']} · {float(r['compatibility_score']):.2f}", width="stretch")

with tab_rhythm:
    try:
        rhythm_preview, rhythm_fig, rhythm_table, _, _, course_h = core.estimate_mortar_rhythm(
            img, [damage_mask, brick_mask], 0, 1, reference_bboxes=None,
        )
        st.caption("แนวร่องปูนแนวนอนรอบพื้นที่เสียหาย ใช้จัดแนวกริดวัสดุ · Detected horizontal mortar joints near the damage.")
        st.image(rhythm_preview, caption=f"Course height ≈ {course_h} px", width="stretch")
        st.pyplot(rhythm_fig, clear_figure=True)
        with st.expander("ตาราง (Table)"):
            st.dataframe(rhythm_table, hide_index=True, width="stretch")
    except Exception as err:
        st.info(f"ตรวจจังหวะปูนไม่ได้ในภาพนี้ · Mortar rhythm not detected ({err})")
    plt.close("all")

with tab_rank:
    top = ranking[["rank", "label", "compatibility_score", "rationale"]].rename(
        columns={"rank": "#", "label": "Material", "compatibility_score": "Score", "rationale": "Why"}
    )
    st.dataframe(top, hide_index=True, width="stretch")
    st.caption("Ranking is a design aid, not an approval decision.")

with tab_export:
    stem = f"match_{img_key[:8]}"
    e1, e2 = st.columns(2)
    e1.download_button("ภาพซ่อม (PNG)", png_bytes(preview), f"{stem}_{row['material_key']}_repair.png", "image/png")
    e2.download_button("ภาพวิเคราะห์ (PNG)", png_bytes(overlay), f"{stem}_selection.png", "image/png")
    e3, e4 = st.columns(2)
    e3.download_button("ตารางวัสดุ (CSV)", schedule.to_csv(index=False).encode("utf-8-sig"),
                       f"{stem}_{row['material_key']}_module_schedule.csv", "text/csv")
    e4.download_button("อันดับวัสดุ (CSV)", ranking.to_csv(index=False).encode("utf-8-sig"),
                       f"{stem}_material_ranking.csv", "text/csv")
    st.download_button("สรุปกริดอิฐ (CSV)", summary.to_csv(index=False).encode("utf-8-sig"),
                       f"{stem}_brick_estimate.csv", "text/csv")

st.caption(
    f"Reference brick {REF_W_MM}×{REF_H_MM} mm · SAM ViT-B point prompts · image read in "
    f"{st.session_state.get('emb_time', 0):.1f} s."
)

# 4. AR ------------------------------------------------------------------
st.markdown('<div class="step">4 · ดูผลซ่อมบนผนังจริง (AR)</div>', unsafe_allow_html=True)
st.caption("หันกล้องหลังไปที่ผนังเดิม แล้วอนุญาตให้ใช้กล้อง · Point the rear camera at the same wall and allow camera access.")
if st.toggle("เปิด AR (Open AR)", key=f"ar_{img_key}"):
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
    else:  # older Streamlit
        components.html(ar_html, height=780, scrolling=False)

