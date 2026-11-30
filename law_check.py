"""Preliminary building-law screening for wall repair (Thailand).

Source rule: กฎกระทรวง ฉบับที่ 11 (พ.ศ. 2528) ออกตามความในพระราชบัญญัติควบคุมอาคาร พ.ศ. 2522
(แก้ไขโดยฉบับที่ 65 พ.ศ. 2558 และฉบับที่ 72 พ.ศ. 2568 — the amendments do not change ข้อ 1 (1)–(3) used here).

ข้อ 1 การกระทำต่อไปนี้ไม่ถือเป็นการดัดแปลงอาคาร
 (1) เปลี่ยนโครงสร้างโดยใช้วัสดุขนาด จำนวน และชนิดเดียวกับของเดิม (ยกเว้น ค.ส.ล. คอนกรีตอัดแรง เหล็กรูปพรรณ)
 (2) เปลี่ยนส่วนที่ไม่เป็นโครงสร้าง โดยใช้วัสดุชนิดเดียวกับของเดิม หรือวัสดุอื่นที่ไม่เพิ่มน้ำหนัก
     ให้แก่โครงสร้างเดิมส่วนหนึ่งส่วนใดเกินร้อยละสิบ
ข้อ 2 การรื้อผนังที่เป็นโครงสร้างของอาคาร ถือเป็นการรื้อถอนอาคาร

This is a screening aid only, not a legal or engineering approval.
"""

# Typical bulk densities (kg/m3) incl. joints — editable in the app.
DENSITY = {
    "thai_clay_brick": 1700,
    "aac_block": 600,
    "concrete_block": 1400,
    "lime_mortar": 1700,
    "cement_mortar": 2100,
    "earthen_mortar": 1700,
    "terracotta_tile": 2000,
    "blue_ceramic_tile": 2300,
    "cotto_tangerine_green_hyg": 2300,
    "mstone_porcelain": 2400,
}
ORIGINAL = {"brick": "thai_clay_brick", "tile": None}

LIMIT_PCT = 10.0


def weight_change_pct(rho_new, rho_old, repair_area_m2, wall_area_m2):
    """Change in panel weight (same thickness) relative to the existing wall panel.

    Using the wall panel as the reference is conservative: the supporting beam/foundation
    carries more than this panel, so the true % on the structure is smaller.
    """
    if wall_area_m2 <= 0 or rho_old <= 0:
        return 0.0
    return 100.0 * repair_area_m2 * (rho_new - rho_old) / (wall_area_m2 * rho_old)


def screen(material_key, wall_type, structural, rho_new, rho_old, repair_area_m2, wall_area_m2):
    """Return (status, clause, note, weight_change_pct). status: "ok" | "permit"."""
    same = material_key == "original_brick_reference" or material_key == ORIGINAL.get(wall_type)
    dpct = weight_change_pct(rho_new, rho_old, repair_area_m2, wall_area_m2)
    if structural:
        if same:
            return "ok", "ข้อ 1(1)", "วัสดุขนาด/ชนิดเดียวกับของเดิม — ไม่ถือเป็นการดัดแปลง", dpct
        return ("permit", "ข้อ 1(1) ไม่เข้าข่าย",
                "ผนังรับน้ำหนักเปลี่ยนเป็นวัสดุอื่น — ถือเป็นการดัดแปลง ต้องขออนุญาตและให้วิศวกรตรวจ", dpct)
    if same:
        return "ok", "ข้อ 1(2)", "วัสดุชนิดเดียวกับของเดิม — ไม่ถือเป็นการดัดแปลง", dpct
    if dpct <= LIMIT_PCT:
        chg = f"น้ำหนักลดลง {abs(dpct):.2f}%" if dpct < 0 else f"น้ำหนักเพิ่ม {dpct:.2f}%"
        return "ok", "ข้อ 1(2)", f"ผลคัดกรองเบื้องต้น: {chg} (เกณฑ์: เพิ่มได้ไม่เกิน 10%) — ต้องตรวจน้ำหนักที่เพิ่มต่อโครงสร้างเดิม", dpct
    return "permit", "ข้อ 1(2) ไม่เข้าข่าย", f"น้ำหนักเพิ่ม {dpct:+.2f}% (เกิน +10%) — ถือเป็นการดัดแปลง ต้องขออนุญาต", dpct


REUSE_NOTES = [
    "การเปลี่ยนการใช้อาคาร (adaptive reuse) บางประเภทต้องขออนุญาตตาม พ.ร.บ.ควบคุมอาคาร พ.ศ. 2522 "
    "และอาจต้องผ่านข้อกำหนดของการใช้งานใหม่ (หนีไฟ น้ำหนักบรรทุก ทางออก) — ตรวจกับสำนักงานเขต/ท้องถิ่น",
    "อาคารที่ขึ้นทะเบียนโบราณสถาน: การซ่อมแซมหรือเปลี่ยนแปลงต้องได้รับอนุญาตจากกรมศิลปากร "
    "(พ.ร.บ.โบราณสถาน โบราณวัตถุ ศิลปวัตถุ และพิพิธภัณฑสถานแห่งชาติ พ.ศ. 2504)",
    "กฎกระทรวงฉบับที่ 11 ข้อ 1 วรรคท้าย: การกระทำต้องไม่ขัดกับกฎกระทรวงตามมาตรา 8 และข้อบัญญัติท้องถิ่น",
]
