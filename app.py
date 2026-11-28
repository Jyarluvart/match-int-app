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


def run_analysis(img, damage_mask, brick_mask):
    masks = [damage_mask, brick_mask]
    fig, summary, grid = core.estimate_offset_bricks(
        img, masks, 0, 1, 0.50, 0.08, 0.18, 0, 0, "Running bond", None, None,
    )
    plt.close(fig)
    s = summary.iloc[0]
    ranking = core.compute_material_ranking(
        load_materials(), int(s["brick_width_px"]), int(s["brick_height_px"]), REF_W_MM, REF_H_MM,
    )
    ranking = ranking[(ranking["width_mm"] > 0) & (ranking["height_mm"] > 0)].reset_index(drop=True)
    return s, grid, ranking


def render_repair(img, damage_mask, brick_mask, grid, row):
    preview, schedule, layout, _, _ = core.material_preview_for_row(
        img, [damage_mask, brick_mask], 1, damage_mask, grid, row,
        "Auto per material pattern", "Auto per material", "Feather only", "Smooth repair scenario",
        0.95, False, (25, 25, 25), 9, False,
    )
    return preview, schedule, layout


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
try:
    s, grid, ranking = run_analysis(img, damage_mask, brick_mask)
except Exception as err:
    st.error(f"วิเคราะห์ไม่สำเร็จ ลองแตะใหม่ · Analysis failed, try tapping again. ({err})")
    st.stop()

px_per_mm_x = max(1e-6, float(s["brick_width_px"]) / REF_W_MM)
px_per_mm_y = max(1e-6, float(s["brick_height_px"]) / REF_H_MM)
area_m2 = float((damage_mask > 0).sum()) / (px_per_mm_x * px_per_mm_y) / 1_000_000.0
m1, m2 = st.columns(2)
m1.metric("อิฐที่ต้องซ่อม (Bricks)", int(s["estimated_missing_bricks"]))
m2.metric("พื้นที่เสียหาย (Area)", f"{area_m2:.2f} m²")

labels = ranking["label"].astype(str).tolist()
choice = st.selectbox("วัสดุซ่อม (Repair material)", labels, index=0)
row = ranking[ranking["label"].astype(str) == choice].iloc[0]
with st.spinner("กำลังสร้างภาพจำลองการซ่อม · Rendering repair…"):
    preview, schedule, layout = render_repair(img, damage_mask, brick_mask, grid, row)
st.image(preview, caption=f"{choice} · {int(len(schedule))} modules · {layout}", width="stretch")

st.markdown("**อันดับวัสดุที่เหมาะสม (Material ranking)**")
top = ranking.head(5)[["rank", "label", "compatibility_score", "rationale"]].rename(
    columns={"rank": "#", "label": "Material", "compatibility_score": "Score", "rationale": "Why"}
)
st.dataframe(top, hide_index=True, width="stretch")
st.caption(
    f"Reference brick {REF_W_MM}×{REF_H_MM} mm · SAM ViT-B point prompts · image read in "
    f"{st.session_state.get('emb_time', 0):.1f} s. Ranking is a design aid, not an approval decision."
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

