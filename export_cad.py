"""CAD (DXF) and BIM (IFC4) export of the MATCH repair plan.

Both writers are dependency-free. Units are millimetres. The wall is an elevation:
image x -> X, image up -> Z (DXF uses X/Y on the drawing plane), wall depth -> Y.
"""
from __future__ import annotations

import time
import uuid

import cv2
import numpy as np

_B64 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"


def _guid() -> str:
    """IFC compressed GUID (22 chars)."""
    n = uuid.uuid4().int
    out = []
    for _ in range(22):
        out.append(_B64[n % 64])
        n //= 64
    return "".join(reversed(out))


def _sc(mm):
    return (mm, mm) if not isinstance(mm, (tuple, list)) else (float(mm[0]), float(mm[1]))


def _damage_outline(damage_mask, mm, h_img):
    mx, my = _sc(mm)
    m = (np.asarray(damage_mask) > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cs:
        if cv2.contourArea(c) < 20:
            continue
        c = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2)
        polys.append([(float(x) * mx, float(h_img - y) * my) for x, y in c])
    return polys


def _bricks(grid, mm, h_img):
    mx, my = _sc(mm)
    out = []
    for _, r in grid.iterrows():
        x0, x1 = float(r["x0"]) * mx, float(r["x1"]) * mx
        z0, z1 = float(h_img - r["y1"]) * my, float(h_img - r["y0"]) * my
        out.append((int(r["brick_id"]), x0, z0, x1, z1, float(r.get("overlap_ratio", 1.0))))
    return out


# ---------------------------------------------------------------- DXF (R12 ASCII)
def to_dxf(grid, damage_mask, mm_per_px, h_img, material="", ref_box=None) -> bytes:
    L = []

    def g(code, val):
        L.append(f"{code}\n{val}")

    def poly(pts, layer):
        g(0, "POLYLINE"); g(8, layer); g(66, 1); g(70, 1)
        for x, y in pts:
            g(0, "VERTEX"); g(8, layer); g(10, f"{x:.2f}"); g(20, f"{y:.2f}"); g(30, 0.0)
        g(0, "SEQEND"); g(8, layer)

    def text(x, y, h, s, layer):
        g(0, "TEXT"); g(8, layer); g(10, f"{x:.2f}"); g(20, f"{y:.2f}"); g(30, 0.0); g(40, f"{h:.2f}"); g(1, s)

    layers = [("MATCH_DAMAGE", 1), ("MATCH_REPAIR_BRICKS", 3), ("MATCH_BRICK_ID", 7), ("MATCH_REFERENCE", 5), ("MATCH_NOTES", 8)]
    g(0, "SECTION"); g(2, "HEADER"); g(9, "$ACADVER"); g(1, "AC1009"); g(9, "$INSBASE"); g(10, 0.0); g(20, 0.0); g(30, 0.0)
    g(0, "ENDSEC")
    g(0, "SECTION"); g(2, "TABLES"); g(0, "TABLE"); g(2, "LAYER"); g(70, len(layers))
    for name, col in layers:
        g(0, "LAYER"); g(2, name); g(70, 0); g(62, col); g(6, "CONTINUOUS")
    g(0, "ENDTAB"); g(0, "ENDSEC")
    g(0, "SECTION"); g(2, "ENTITIES")
    for p in _damage_outline(damage_mask, mm_per_px, h_img):
        poly(p, "MATCH_DAMAGE")
    bricks = _bricks(grid, mm_per_px, h_img)
    for bid, x0, z0, x1, z1, _o in bricks:
        poly([(x0, z0), (x1, z0), (x1, z1), (x0, z1)], "MATCH_REPAIR_BRICKS")
        th = max(8.0, (z1 - z0) * 0.45)
        text(x0 + th * 0.4, z0 + (z1 - z0 - th) / 2, th, str(bid), "MATCH_BRICK_ID")
    if ref_box is not None:
        rx0, ry0, rx1, ry1 = ref_box
        mx, my = _sc(mm_per_px)
        poly([(rx0 * mx, (h_img - ry1) * my), (rx1 * mx, (h_img - ry1) * my),
              (rx1 * mx, (h_img - ry0) * my), (rx0 * mx, (h_img - ry0) * my)], "MATCH_REFERENCE")
    note = f"MATCH repair plan | units mm | {len(bricks)} repair units | {material}"
    text(0, -60, 18, note, "MATCH_NOTES")
    g(0, "ENDSEC"); g(0, "EOF")
    return ("\n".join(L) + "\n").encode("ascii", "replace")


# ---------------------------------------------------------------- IFC4
def to_ifc(grid, mm_per_px, h_img, depth_mm=100.0, material="", project="MATCH repair plan") -> bytes:
    lines = []
    n = [0]

    def e(s):
        n[0] += 1
        lines.append(f"#{n[0]}={s};")
        return f"#{n[0]}"

    def q(s):
        return "'" + str(s).replace("'", "''").encode("ascii", "replace").decode() + "'"

    now = int(time.time())
    origin = e("IFCCARTESIANPOINT((0.,0.,0.))")
    zdir = e("IFCDIRECTION((0.,0.,1.))")
    xdir = e("IFCDIRECTION((1.,0.,0.))")
    world = e(f"IFCAXIS2PLACEMENT3D({origin},{zdir},{xdir})")
    ctx = e(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,{world},$)")
    body_ctx = e(f"IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,{ctx},$,.MODEL_VIEW.,$)")
    u_len = e("IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.)")
    u_area = e("IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.)")
    u_vol = e("IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.)")
    units = e(f"IFCUNITASSIGNMENT(({u_len},{u_area},{u_vol}))")
    person = e("IFCPERSON($,$,'MATCH',$,$,$,$,$)")
    org = e("IFCORGANIZATION($,'MATCH',$,$,$)")
    po = e(f"IFCPERSONANDORGANIZATION({person},{org},$)")
    app = e(f"IFCAPPLICATION({org},'1.0','MATCH','MATCH')")
    own = e(f"IFCOWNERHISTORY({po},{app},$,.ADDED.,{now},{po},{app},{now})")
    proj = e(f"IFCPROJECT({q(_guid())},{own},{q(project)},$,$,$,$,({ctx}),{units})")
    site_pl = e(f"IFCLOCALPLACEMENT($,{world})")
    site = e(f"IFCSITE({q(_guid())},{own},'Site',$,$,{site_pl},$,$,.ELEMENT.,$,$,$,$,$)")
    bld_pl = e(f"IFCLOCALPLACEMENT({site_pl},{world})")
    bld = e(f"IFCBUILDING({q(_guid())},{own},'Building',$,$,{bld_pl},$,$,.ELEMENT.,$,$,$)")
    st_pl = e(f"IFCLOCALPLACEMENT({bld_pl},{world})")
    storey = e(f"IFCBUILDINGSTOREY({q(_guid())},{own},'Repair wall',$,$,{st_pl},$,$,.ELEMENT.,0.)")
    e(f"IFCRELAGGREGATES({q(_guid())},{own},$,$,{proj},({site}))")
    e(f"IFCRELAGGREGATES({q(_guid())},{own},$,$,{site},({bld}))")
    e(f"IFCRELAGGREGATES({q(_guid())},{own},$,$,{bld},({storey}))")

    # brick placement: local Z = -Y (extrude into wall), local X = X, local Y = +Z (up)
    ax = e("IFCDIRECTION((0.,-1.,0.))")
    mat = e(f"IFCMATERIAL({q(material or 'Repair brick')},$,$)")
    elems = []
    for bid, x0, z0, x1, z1, ov in _bricks(grid, mm_per_px, h_img):
        w, h = x1 - x0, z1 - z0
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        p = e(f"IFCCARTESIANPOINT(({cx:.2f},0.,{cz:.2f}))")
        a = e(f"IFCAXIS2PLACEMENT3D({p},{ax},{xdir})")
        lp = e(f"IFCLOCALPLACEMENT({st_pl},{a})")
        prof = e(f"IFCRECTANGLEPROFILEDEF(.AREA.,$,$,{w:.2f},{h:.2f})")
        solid = e(f"IFCEXTRUDEDAREASOLID({prof},{world},{zdir},{depth_mm:.2f})")
        shape = e(f"IFCSHAPEREPRESENTATION({body_ctx},'Body','SweptSolid',({solid}))")
        pds = e(f"IFCPRODUCTDEFINITIONSHAPE($,$,({shape}))")
        el = e(f"IFCBUILDINGELEMENTPROXY({q(_guid())},{own},{q(f'Repair brick {bid}')},"
               f"{q(material)},$,{lp},{pds},{q(f'MATCH-{bid}')},.ELEMENT.)")
        props = [
            e(f"IFCPROPERTYSINGLEVALUE('BrickID',$,IFCINTEGER({bid}),$)"),
            e(f"IFCPROPERTYSINGLEVALUE('Material',$,IFCLABEL({q(material)}),$)"),
            e(f"IFCPROPERTYSINGLEVALUE('Width_mm',$,IFCLENGTHMEASURE({w:.1f}),$)"),
            e(f"IFCPROPERTYSINGLEVALUE('Height_mm',$,IFCLENGTHMEASURE({h:.1f}),$)"),
            e(f"IFCPROPERTYSINGLEVALUE('OverlapRatio',$,IFCREAL({ov:.3f}),$)"),
        ]
        ps = e(f"IFCPROPERTYSET({q(_guid())},{own},'MATCH_Repair',$,({','.join(props)}))")
        e(f"IFCRELDEFINESBYPROPERTIES({q(_guid())},{own},$,$,({el}),{ps})")
        elems.append(el)
    if elems:
        e(f"IFCRELCONTAINEDINSPATIALSTRUCTURE({q(_guid())},{own},$,$,({','.join(elems)}),{storey})")
        e(f"IFCRELASSOCIATESMATERIAL({q(_guid())},{own},$,$,({','.join(elems)}),{mat})")

    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    head = ("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');\n"
            f"FILE_NAME('match_repair.ifc','{ts}',('MATCH'),('MATCH'),'MATCH','MATCH','');\n"
            "FILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n")
    return (head + "\n".join(lines) + "\nENDSEC;\nEND-ISO-10303-21;\n").encode("ascii")
