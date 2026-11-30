"""Adaptive reuse: replace drawn parts of a wall with another material, check weight against
Ministerial Regulation No. 11 (กฎกระทรวง ฉบับที่ 11 พ.ศ. 2528) and estimate embodied carbon.

Carbon factors (A1–A3, cradle-to-gate) come from TGO Emission Factor (CFP) list,
Thai National LCI Database (TIIS-MTEC-NSTDA), update April 2026, IPCC 2013 GWP100.
Frames, fixings and mortar are not included. Screening aid only.
"""
import cv2
import numpy as np

# key: label, density kg/m3, default thickness mm, EF kgCO2e/kg, EF source
# materials whose EF is a proxy from a comparable product EPD, not a TGO value
PROXY_EF = {"plywood_ext"}

MATERIALS = {
    "keep": ("คงผนังเดิม (ไม่เปลี่ยน)", None, None, None, ""),
    "opening": ("ช่องเปิดโล่ง (Opening)", 0.0, 0.0, 0.0, "—"),
    "glass_clear": ("กระจกใสแผ่นเรียบ (Flat glass)", 2500.0, 10.0, 1.2709, "TGO EF (CFP) #507 กระจกแผ่นเรียบ · Thai LCI"),
    "glass_igu": ("กระจกฉนวนความร้อน (Insulating glass)", 2500.0, 12.0, 1.7043, "TGO EF (CFP) #510 กระจกฉนวนความร้อน · Thai LCI"),
    "plywood_ext": ("ไม้อัดภายนอก มอก. 15 มม. (Exterior plywood)", 600.0, 15.0, 0.456,
                    "† ค่าประมาณจาก EPD ของไม้อัดเทียบเคียง (ไม่ใช่ค่า อบก.): EAGON Plywood, ชิลี · EPD-IES-0032878 · "
                    "GWP-fossil A1–A3 228 kgCO₂e/ม³ ÷ 500 กก./ม³ = 0.456 kgCO₂e/กก. · ความหนาแน่นไม้อัดที่ใช้ ≈600 kg/m³"),
    "fibre_cement_siding": ("ไม้ฝาไฟเบอร์ซีเมนต์ (ภายนอกได้)", 1500.0, 8.0, None,
                            "ยังไม่มีค่า EF จาก อบก. · ความหนาแน่นจากไม้ฝา DURAONE 20×400×0.8 ซม. หนัก 9.7 กก. (HomePro) ≈ 1,500 kg/m³"),
    "aac_block": ("อิฐมวลเบา (AAC block)", 600.0, 75.0, 190.0 / 600.0,
                  "TGO CFP FY25-244-03-1946 อิฐมวลเบาคิวคอน G2 190 kgCO₂e/ลบ.ม. (B2B)"),
}
LABEL_TO_KEY = {v[0]: k for k, v in MATERIALS.items()}
# what is inside the box today: label, density kg/m3 (None = the wall values), thickness mm
OLD = {
    "wall": ("ผนังเดิม (ตามค่าผนังด้านล่าง)", None, None),
    "clay_half": ("อิฐมอญ ก่อครึ่งแผ่น (100 มม.)", 1700.0, 100.0),
    "clay_full": ("อิฐมอญ ก่อเต็มแผ่น (200 มม.)", 1700.0, 200.0),
    "concrete_block": ("อิฐบล็อก (70 มม.)", 1400.0, 70.0),
    "aac_old": ("อิฐมวลเบา (75 มม.)", 600.0, 75.0),
    "timber_board": ("แผ่นไม้ปิดช่องเดิม (25 มม.)", 650.0, 25.0),
    "glass_old": ("กระจกเดิม (6 มม.)", 2500.0, 6.0),
    "open_old": ("ช่องเปิดเดิม (ว่าง)", 0.0, 0.0),
    "custom": ("อื่นๆ (กรอกความหนา/ความหนาแน่นเอง)", None, None),
}
OLD_LABEL_TO_KEY = {v[0]: k for k, v in OLD.items()}
LIMIT_PCT = 10.0
SQFT_PER_M2 = 10.7639

# Unit costs per m2, ex-VAT: (material, labour, source). None = no Thai reference price found.
COST = {
    "opening": (0.0, 0.0, "ไม่มีวัสดุ (ไม่รวมค่ารื้อ/ทับหลัง)"),
    "glass_clear": (42.05 * SQFT_PER_M2, 16 * SQFT_PER_M2,
                    "กระจกใส 10 มม. AGC 42.05 บ./ตร.ฟ. (ราคากระทรวงพาณิชย์ กทม.) · ค่าแรง ว480 ข้อ 2.5.7 16 บ./ตร.ฟ."),
    "glass_igu": (155 * SQFT_PER_M2, 16 * SQFT_PER_M2,
                  "กระจกอินซูเลท BSG GLASS 155 บ./ตร.ฟ. (ราคาผู้ผลิตบน Wazzadu ไม่ใช่ราคา สนค.) · ค่าแรง ว480 ข้อ 2.5.7 16 บ./ตร.ฟ."),
    "plywood_ext": (1560 / (1.22 * 2.44), 95.0,
                    "ไม้อัดภายนอก มอก. 15 มม. ตราเข็มทิศ ฿1,560/แผ่น (ใบราคาปี 2569, ไม่รวม VAT; คิดแผ่น 4×8 ฟุต) · ค่าแรง ว480 ข้อ 2.3.2.6 95 บ./ตร.ม."),
    "fibre_cement_siding": (None, None, "ยังไม่มีราคาอ้างอิงในบัญชีราคาไทย (ใส่ราคาที่สืบได้เอง)"),
    "aac_block": (45.0 / (0.6 * 0.2), 73.0, "อิฐมวลเบา 20×60×7.5 ซม. ฿45/ก้อน · ค่าแรง ว480 ข้อ 2.3 73 บ./ตร.ม."),
}


def cost_of(key, area_m2, factor_f):
    """Return (direct cost, ราคากลาง incl. Factor F) or (None, None) when no reference price."""
    mat, lab, _ = COST.get(key, (None, None, ""))
    if mat is None:
        return None, None
    direct = area_m2 * (mat + lab)
    return direct, direct * factor_f


def region_rows(regions, mm_per_px_xy, wall, defaults_thk=None):
    """regions: list of dicts {x0,y0,x1,y1,key,thk}. wall: dict(area_m2, thk_mm, rho)."""
    mx, my = mm_per_px_xy
    out = []
    for i, r in enumerate(regions, 1):
        w_mm = abs(r["x1"] - r["x0"]) * mx
        h_mm = abs(r["y1"] - r["y0"]) * my
        area = w_mm * h_mm / 1e6 * float(r.get("fill", 1.0))   # fill < 1 when the box came from a SAM mask
        label, rho, thk0, ef, src = MATERIALS[r["key"]]
        okey = r.get("old", "wall")
        olabel, orho, othk = OLD.get(okey, OLD["wall"])
        if okey == "custom":
            orho, othk = float(r.get("old_rho", wall["rho"])), float(r.get("old_thk", wall["thk_mm"]))
            olabel = f"อื่นๆ ({othk:g} มม., {orho:g} kg/m³)"
        elif orho is None:
            orho, othk = wall["rho"], wall["thk_mm"]
        old_kg = area * othk / 1000.0 * orho
        if r["key"] == "keep":
            new_kg, co2 = old_kg, 0.0
        else:
            thk = float(r.get("thk") or thk0 or 0.0)
            new_kg = area * thk / 1000.0 * rho
            co2 = None if ef is None else new_kg * ef
        out.append({
            "พื้นที่": f"R{i}", "วัสดุเดิม": olabel, "วัสดุใหม่": label, "กว้าง×สูง (ม.)": f"{w_mm/1000:.2f}×{h_mm/1000:.2f}",
            "พื้นที่ (ตร.ม.)": round(area, 3), "% ของผนัง": round(100 * area / max(1e-9, wall["area_m2"]), 2),
            "น้ำหนักเดิม (กก.)": round(old_kg, 1), "น้ำหนักใหม่ (กก.)": round(new_kg, 1),
            "เปลี่ยน (กก.)": round(new_kg - old_kg, 1),
            "คาร์บอนแฝงของวัสดุซ่อม (kgCO₂e)": None if co2 is None else round(co2, 2), "แหล่งค่า EF": src,
            "_key": r["key"],
            "_changed": r["key"] != "keep", "_opening": r["key"] == "opening",
            "_area": area, "_old_is_wall": okey == "wall", "_old_kg": old_kg,
        })
    return out


def verdict(rows, wall, structural):
    # existing wall weight: masonry everywhere except boxes whose current infill is something else
    other = [r for r in rows if not r["_old_is_wall"]]
    wall_kg = (max(0.0, wall["area_m2"] - sum(r["_area"] for r in other)) * wall["thk_mm"] / 1000.0 * wall["rho"]
               + sum(r["_old_kg"] for r in other))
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
        chg = f"น้ำหนักลดลง {abs(d_pct):.2f}% (เบาลง)" if d_pct < 0 else f"น้ำหนักเพิ่มขึ้น {d_pct:.2f}%"
        return ("ok", "ข้อ 1(2)–(3)",
                f"ผลคัดกรองเบื้องต้น (ผนังไม่รับน้ำหนัก): {chg} เมื่อเทียบน้ำหนักผนังทั้งแผง — อยู่ในเกณฑ์ ≤ 10% · ต้องตรวจน้ำหนักที่เพิ่มต่อโครงสร้างเดิม (คาน/พื้นที่รับผนัง) ก่อนสรุปว่าไม่ถือเป็นการดัดแปลง", d_pct, area_pct)
    return ("permit", "ข้อ 1(2)–(3) ไม่เข้าข่าย",
            f"น้ำหนักเพิ่ม {d_pct:+.2f}% (เกิน +10%) — ถือเป็นการดัดแปลง ต้องขออนุญาต", d_pct, area_pct)


# flat, minimal colours per material (RGB)
COLOR = {
    "glass_clear": (168, 210, 230),
    "glass_igu": (118, 170, 205),
    "plywood_ext": (192, 140, 88),
    "aac_block": (222, 219, 211),
    "fibre_cement_siding": (150, 112, 84),
    "opening": (40, 40, 42),
}


def render(img_rgb, regions, alpha=0.55):
    """Mask-style preview, like the Segment tab: translucent flat colour per material + thin outline."""
    out = img_rgb.copy()
    for i, r in enumerate(regions, 1):
        x0, x1 = sorted((int(r["x0"]), int(r["x1"])))
        y0, y1 = sorted((int(r["y0"]), int(r["y1"])))
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(out.shape[1], x1), min(out.shape[0], y1)
        if x1 - x0 < 3 or y1 - y0 < 3 or r["key"] not in COLOR:
            continue
        col = np.array(COLOR[r["key"]], np.float32)
        edge = tuple(int(c * 0.75) for c in COLOR[r["key"]])
        m = r.get("mask")
        if m is not None and m.shape[:2] == out.shape[:2]:
            mk = m > 0
            out[mk] = np.clip((1 - alpha) * out[mk].astype(np.float32) + alpha * col, 0, 255).astype(np.uint8)
            cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, edge, max(1, out.shape[1] // 600), cv2.LINE_AA)
        else:
            roi = out[y0:y1, x0:x1].astype(np.float32)
            out[y0:y1, x0:x1] = np.clip((1 - alpha) * roi + alpha * col, 0, 255).astype(np.uint8)
            cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), edge, max(1, out.shape[1] // 600), cv2.LINE_AA)
        fs = max(0.5, out.shape[1] / 1600)
        txt = (255, 255, 255)
        cv2.putText(out, f"R{i}", (x0 + 8, y0 + int(28 * fs) + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, txt, 2, cv2.LINE_AA)
    return out
