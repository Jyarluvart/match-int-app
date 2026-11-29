"""Adaptive reuse: replace drawn parts of a wall with another material, check weight against
Ministerial Regulation No. 11 (กฎกระทรวง ฉบับที่ 11 พ.ศ. 2528) and estimate embodied carbon.

Carbon factors (A1–A3, cradle-to-gate) come from TGO Emission Factor (CFP) list,
Thai National LCI Database (TIIS-MTEC-NSTDA), update April 2026, IPCC 2013 GWP100.
Frames, fixings and mortar are not included. Screening aid only.
"""
import cv2
import numpy as np

# key: label, density kg/m3, default thickness mm, EF kgCO2e/kg, EF source
MATERIALS = {
    "keep": ("คงผนังเดิม (ไม่เปลี่ยน)", None, None, None, ""),
    "opening": ("ช่องเปิดโล่ง (Opening)", 0.0, 0.0, 0.0, "—"),
    "glass_clear": ("กระจกใสแผ่นเรียบ (Flat glass)", 2500.0, 10.0, 1.2709, "TGO CFP #507 กระจกแผ่นเรียบ"),
    "glass_igu": ("กระจกฉนวนความร้อน (Insulating glass)", 2500.0, 12.0, 1.7043, "TGO CFP #510 กระจกฉนวนความร้อน"),
    "rubberwood_panel": ("แผ่นไม้ยางพาราประสาน (Laminated rubberwood)", 650.0, 20.0, 0.2191,
                         "TGO CFP #274 ไม้ยางพาราประสาน AB"),
    "aac_block": ("อิฐมวลเบา (AAC block)", 600.0, 75.0, None, "ไม่มีค่าใน TGO CFP list"),
}
LABEL_TO_KEY = {v[0]: k for k, v in MATERIALS.items()}
LIMIT_PCT = 10.0


def region_rows(regions, mm_per_px_xy, wall, defaults_thk=None):
    """regions: list of dicts {x0,y0,x1,y1,key,thk}. wall: dict(area_m2, thk_mm, rho)."""
    mx, my = mm_per_px_xy
    out = []
    for i, r in enumerate(regions, 1):
        w_mm = abs(r["x1"] - r["x0"]) * mx
        h_mm = abs(r["y1"] - r["y0"]) * my
        area = w_mm * h_mm / 1e6
        label, rho, thk0, ef, src = MATERIALS[r["key"]]
        old_kg = area * wall["thk_mm"] / 1000.0 * wall["rho"]
        if r["key"] == "keep":
            new_kg, co2 = old_kg, 0.0
        else:
            thk = float(r.get("thk") or thk0 or 0.0)
            new_kg = area * thk / 1000.0 * rho
            co2 = None if ef is None else new_kg * ef
        out.append({
            "พื้นที่": f"R{i}", "วัสดุใหม่": label, "กว้าง×สูง (ม.)": f"{w_mm/1000:.2f}×{h_mm/1000:.2f}",
            "พื้นที่ (ตร.ม.)": round(area, 3), "% ของผนัง": round(100 * area / max(1e-9, wall["area_m2"]), 2),
            "น้ำหนักเดิม (กก.)": round(old_kg, 1), "น้ำหนักใหม่ (กก.)": round(new_kg, 1),
            "เปลี่ยน (กก.)": round(new_kg - old_kg, 1),
            "Embodied carbon (kgCO₂e)": None if co2 is None else round(co2, 2), "แหล่งค่าคาร์บอน": src,
            "_changed": r["key"] != "keep", "_opening": r["key"] == "opening",
        })
    return out


def verdict(rows, wall, structural):
    wall_kg = wall["area_m2"] * wall["thk_mm"] / 1000.0 * wall["rho"]
    d_kg = sum(r["เปลี่ยน (กก.)"] for r in rows)
    d_pct = 100.0 * d_kg / max(1e-9, wall_kg)
    area_pct = sum(r["% ของผนัง"] for r in rows if r["_changed"])
    changed = any(r["_changed"] for r in rows)
    if not changed:
        return "ok", "—", "ยังไม่มีการเปลี่ยนวัสดุ", d_pct, area_pct
    if structural:
        clause = "ข้อ 1(1) ไม่เข้าข่าย · ข้อ 2"
        return ("permit", clause, "ผนังรับน้ำหนัก: เปลี่ยนวัสดุ/เจาะช่องเปิด ถือเป็นการดัดแปลง และการรื้อผนังโครงสร้างถือเป็นการรื้อถอน "
                "— ต้องขออนุญาตและให้วิศวกรออกแบบ", d_pct, area_pct)
    if d_pct <= LIMIT_PCT:
        return ("ok", "ข้อ 1(2)–(3)",
                f"ผนังไม่รับน้ำหนัก: น้ำหนักเปลี่ยน {d_pct:+.2f}% (ไม่เกิน +10%) — ไม่ถือเป็นการดัดแปลงอาคาร", d_pct, area_pct)
    return ("permit", "ข้อ 1(2)–(3) ไม่เข้าข่าย",
            f"น้ำหนักเพิ่ม {d_pct:+.2f}% (เกิน +10%) — ถือเป็นการดัดแปลง ต้องขออนุญาต", d_pct, area_pct)


def _wood(h, w, seed=3):
    rng = np.random.default_rng(seed)
    y = np.arange(h)[:, None].astype(np.float32)
    x = np.arange(w)[None, :].astype(np.float32)
    grain = np.sin(y * 0.55 + 3 * np.sin(x * 0.02 + y * 0.05)) * 0.5 + 0.5
    base = np.array([176, 124, 78], np.float32)
    img = base * (0.82 + 0.22 * grain[..., None]) + rng.normal(0, 4, (h, w, 1))
    plank = max(14, h // 6)
    img[(np.arange(h) % plank) < 2] *= 0.7
    return np.clip(img, 0, 255).astype(np.uint8)


def render(img_rgb, regions, color_map=None):
    out = img_rgb.copy()
    for i, r in enumerate(regions, 1):
        x0, x1 = sorted((int(r["x0"]), int(r["x1"])))
        y0, y1 = sorted((int(r["y0"]), int(r["y1"])))
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(out.shape[1] - 1, x1), min(out.shape[0] - 1, y1)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        h, w = y1 - y0, x1 - x0
        k = r["key"]
        roi = out[y0:y1, x0:x1].astype(np.float32)
        if k in ("glass_clear", "glass_igu"):
            sky = np.linspace(np.array([205, 228, 240]), np.array([150, 185, 205]), h)[:, None, :]
            refl = np.zeros((h, w, 1), np.float32)
            for t in (0.25, 0.55):
                xs = (np.arange(w)[None, :] - (np.arange(h)[:, None] * 0.6) - t * w)
                refl[..., 0] += np.exp(-(xs / (0.06 * w + 1)) ** 2) * 0.5
            roi = 0.18 * roi + 0.82 * sky + 60 * refl
            if k == "glass_igu":
                roi[:, w // 2 - 1:w // 2 + 2] = (90, 90, 95)
            fr = max(3, min(h, w) // 25)
            roi[:fr], roi[-fr:], roi[:, :fr], roi[:, -fr:] = 70, 70, 70, 70
        elif k == "rubberwood_panel":
            roi = _wood(h, w).astype(np.float32)
        elif k == "aac_block":
            g = np.full((h, w, 3), 218, np.float32)
            bh, bw = max(8, h // 5), max(24, w // 3)
            for yy in range(0, h, bh):
                g[yy:yy + 1] = 185
                off = (yy // bh % 2) * bw // 2
                for xx in range(off, w, bw):
                    g[yy:yy + bh, xx:xx + 1] = 185
            roi = g
        elif k == "opening":
            roi = roi * 0.25
        out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)
        col = (255, 196, 0) if k != "keep" else (180, 180, 180)
        cv2.rectangle(out, (x0, y0), (x1, y1), col, max(2, out.shape[1] // 400))
        cv2.putText(out, f"R{i}", (x0 + 6, y0 + 26), cv2.FONT_HERSHEY_SIMPLEX, max(0.6, out.shape[1] / 1400),
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out
