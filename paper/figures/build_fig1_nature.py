import os, io, base64, math, subprocess
import numpy as np
import cv2
from PIL import Image

OUT_DIR = "/home/faraz/Projects/adip/paper/figures"
IMG_PATH = "/home/faraz/Projects/adip/dataset/IDRiD/A. Segmentation/1. Original Images/a. Training Set/IDRiD_01.jpg"

bgr = cv2.imread(IMG_PATH)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
ys, xs = np.where(gray > 15)
crop = rgb[ys.min():ys.max(), xs.min():xs.max()]
h, w = crop.shape[:2]
s = max(h, w)
sq = np.zeros((s, s, 3), dtype=np.uint8)
sq[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = crop
sq = cv2.resize(sq, (512, 512), interpolation=cv2.INTER_AREA)

fov_x, fov_y = 228, 268
od_x, od_y = 398, 250

def to_b64(img_rgb):
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def ben_graham(img_rgb, sigma=18):
    blur = cv2.GaussianBlur(img_rgb, (0, 0), sigma)
    bg = cv2.addWeighted(img_rgb, 4.0, blur, -4.0, 128.0)
    mask = (cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) > 12).astype(np.uint8)
    bg[mask == 0] = 0
    return bg

# 1. Input fundus with clean thin Fovea (+) & OD (o) markers
img1 = sq.copy()
cv2.circle(img1, (od_x, od_y), 32, (255, 255, 255), 3, cv2.LINE_AA)
cv2.line(img1, (fov_x - 14, fov_y), (fov_x + 14, fov_y), (255, 255, 255), 3, cv2.LINE_AA)
cv2.line(img1, (fov_x, fov_y - 14), (fov_x, fov_y + 14), (255, 255, 255), 3, cv2.LINE_AA)
b64_raw = to_b64(img1)

# 2. OD-Canonicalized ETDRS overlay (clean thin white/gold lines)
img2 = sq.copy()
r1, r2, r3 = 44, 120, 205
for r in (r1, r2, r3):
    cv2.circle(img2, (fov_x, fov_y), r, (255, 245, 200), 2, cv2.LINE_AA)
for deg in [45, 135, 225, 315]:
    rad = math.radians(deg)
    cv2.line(img2,
             (int(fov_x + r1*math.cos(rad)), int(fov_y + r1*math.sin(rad))),
             (int(fov_x + r3*math.cos(rad)), int(fov_y + r3*math.sin(rad))),
             (255, 245, 200), 2, cv2.LINE_AA)
cv2.arrowedLine(img2, (fov_x + 6, fov_y), (od_x - 14, od_y), (255, 255, 255), 3, cv2.LINE_AA, tipLength=0.14)
b64_etdrs = to_b64(img2)

# 3. Real RGB + Ben Graham crops
bg_sq = ben_graham(sq)
def patch(img, cx, cy, half=72):
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(512, cx + half), min(512, cy + half)
    return cv2.resize(img[y1:y2, x1:x2], (120, 120), interpolation=cv2.INTER_AREA)

b64_r1 = to_b64(patch(sq, fov_x, fov_y, 65))
b64_r2 = to_b64(patch(sq, fov_x - 85, fov_y, 75))
b64_r3 = to_b64(patch(sq, fov_x, fov_y - 95, 75))
b64_rg = to_b64(cv2.resize(sq, (120, 120), interpolation=cv2.INTER_AREA))

b64_b1 = to_b64(patch(bg_sq, fov_x, fov_y, 65))
b64_b2 = to_b64(patch(bg_sq, fov_x - 85, fov_y, 75))
b64_b3 = to_b64(patch(bg_sq, fov_x, fov_y - 95, 75))
b64_bg = to_b64(cv2.resize(bg_sq, (120, 120), interpolation=cv2.INTER_AREA))

# Pure Nature / IEEE TMI editorial SVG: open white canvas, hairline 0.8pt rules, muted palette, zero shadows
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="410" viewBox="0 0 1360 410">
  <defs>
    <style>
      .sec {{ font-family: Helvetica, Arial, "DejaVu Sans", sans-serif; font-size: 11.5px; font-weight: 700; fill: #111827; }}
      .lbl {{ font-family: Helvetica, Arial, "DejaVu Sans", sans-serif; font-size: 10.5px; font-weight: 400; fill: #1f2937; }}
      .lbl-b {{ font-family: Helvetica, Arial, "DejaVu Sans", sans-serif; font-size: 10.5px; font-weight: 700; fill: #111827; }}
      .small {{ font-family: Helvetica, Arial, "DejaVu Sans", sans-serif; font-size: 9.2px; font-weight: 400; fill: #4b5563; }}
      .math {{ font-family: "DejaVu Serif", Georgia, "Times New Roman", serif; font-size: 10.5px; font-style: italic; fill: #111827; }}
      .math-r {{ font-family: "DejaVu Serif", Georgia, "Times New Roman", serif; font-size: 10.5px; font-style: normal; fill: #111827; }}
    </style>
    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#374151"/>
    </marker>
  </defs>

  <rect width="1360" height="410" fill="#ffffff"/>

  <!-- Top editorial section headers (Nature style: bold letter + regular label) -->
  <text x="20" y="24" class="sec">a</text>
  <text x="34" y="24" class="lbl">Anatomical landmarking &amp; OD-canonicalized ETDRS grid</text>

  <text x="478" y="24" class="sec">b</text>
  <text x="492" y="24" class="lbl">Dual-view extraction &amp; frozen representation</text>

  <text x="866" y="24" class="sec">c</text>
  <text x="880" y="24" class="lbl">Global–local ETDRS MIL &amp; clinical output</text>

  <!-- Subtle hairline outer frames (0.8pt gray, square/minimal corners like Nature) -->
  <rect x="20" y="34" width="438" height="356" fill="none" stroke="#9ca3af" stroke-width="0.8"/>
  <rect x="478" y="34" width="368" height="356" fill="none" stroke="#9ca3af" stroke-width="0.8"/>
  <rect x="866" y="34" width="474" height="356" fill="none" stroke="#9ca3af" stroke-width="0.8"/>

  <!-- ================= PANEL A ================= -->
  <!-- Input Fundus -->
  <image href="{b64_raw}" x="38" y="68" width="142" height="142"/>
  <rect x="38" y="68" width="142" height="142" fill="none" stroke="#374151" stroke-width="0.8"/>
  <text x="109" y="59" text-anchor="middle" class="lbl-b">Input fundus</text>
  <text x="109" y="226" text-anchor="middle" class="small">Fovea (+) &amp; optic disc (○)</text>

  <!-- ResNet-18 Locator (clean flat hairline box) -->
  <line x1="109" y1="234" x2="109" y2="262" stroke="#374151" stroke-width="0.9" marker-end="url(#arr)"/>
  <rect x="38" y="266" width="142" height="58" fill="#f9fafb" stroke="#6b7280" stroke-width="0.9"/>
  <text x="109" y="286" text-anchor="middle" class="lbl-b">ResNet-18 locator</text>
  <text x="109" y="301" text-anchor="middle" class="small">2-ch spatial soft-argmax</text>
  <text x="109" y="315" text-anchor="middle" class="small">IDRiD 3.09% · GAMMA 2.98%</text>

  <!-- Connector to ETDRS -->
  <path d="M 180 295 L 222 295 L 222 139 L 250 139" fill="none" stroke="#374151" stroke-width="0.9" marker-end="url(#arr)"/>

  <!-- OD-Canonicalized ETDRS Fundus -->
  <image href="{b64_etdrs}" x="256" y="68" width="176" height="176"/>
  <rect x="256" y="68" width="176" height="176" fill="none" stroke="#374151" stroke-width="0.8"/>
  <text x="344" y="59" text-anchor="middle" class="lbl-b">OD-canonicalized ETDRS</text>

  <!-- Clean geometric canonical axis note below -->
  <g transform="translate(344, 314)">
    <circle cx="0" cy="0" r="34" fill="none" stroke="#374151" stroke-width="0.8"/>
    <circle cx="0" cy="0" r="20" fill="none" stroke="#374151" stroke-width="0.8"/>
    <circle cx="0" cy="0" r="8" fill="#fef3c7" stroke="#374151" stroke-width="0.8"/>
    <line x1="-24" y1="-24" x2="-5.7" y2="-5.7" stroke="#374151" stroke-width="0.7"/>
    <line x1="24" y1="-24" x2="5.7" y2="-5.7" stroke="#374151" stroke-width="0.7"/>
    <line x1="-24" y1="24" x2="-5.7" y2="5.7" stroke="#374151" stroke-width="0.7"/>
    <line x1="24" y1="24" x2="5.7" y2="5.7" stroke="#374151" stroke-width="0.7"/>
    <line x1="0" y1="0" x2="44" y2="0" stroke="#111827" stroke-width="1.0" marker-end="url(#arr)"/>
    <text x="0" y="-39" text-anchor="middle" class="small">Sup</text>
    <text x="0" y="46" text-anchor="middle" class="small">Inf</text>
    <text x="-50" y="3" text-anchor="middle" class="small">Temp</text>
    <text x="64" y="3" text-anchor="middle" class="small">Nasal (OD)</text>
  </g>
  <text x="344" y="378" text-anchor="middle" class="small">Mirror + rotate to fovea–OD axis (unmasked)</text>

  <!-- Arrow A -> B -->
  <line x1="458" y1="205" x2="474" y2="205" stroke="#374151" stroke-width="1.0" marker-end="url(#arr)"/>

  <!-- ================= PANEL B ================= -->
  <!-- RGB patches -->
  <text x="500" y="64" class="lbl-b">RGB views (9 local + 1 global)</text>
  <image href="{b64_r3}" x="500" y="76" width="54" height="54"/>
  <rect x="500" y="76" width="54" height="54" fill="none" stroke="#ffffff" stroke-width="1"/>
  <image href="{b64_r2}" x="516" y="86" width="54" height="54"/>
  <rect x="516" y="86" width="54" height="54" fill="none" stroke="#ffffff" stroke-width="1"/>
  <image href="{b64_r1}" x="532" y="96" width="54" height="54"/>
  <rect x="532" y="96" width="54" height="54" fill="none" stroke="#374151" stroke-width="0.9"/>
  <text x="543" y="164" text-anchor="middle" class="small">9 ETDRS sectors</text>

  <image href="{b64_rg}" x="606" y="88" width="54" height="54"/>
  <rect x="606" y="88" width="54" height="54" fill="none" stroke="#374151" stroke-width="0.9"/>
  <text x="633" y="156" text-anchor="middle" class="small">Global</text>

  <!-- Ben Graham patches -->
  <text x="500" y="218" class="lbl-b">Ben Graham views (9 local + 1 global)</text>
  <image href="{b64_b3}" x="500" y="230" width="54" height="54"/>
  <rect x="500" y="230" width="54" height="54" fill="none" stroke="#ffffff" stroke-width="1"/>
  <image href="{b64_b2}" x="516" y="240" width="54" height="54"/>
  <rect x="516" y="240" width="54" height="54" fill="none" stroke="#ffffff" stroke-width="1"/>
  <image href="{b64_b1}" x="532" y="250" width="54" height="54"/>
  <rect x="532" y="250" width="54" height="54" fill="none" stroke="#374151" stroke-width="0.9"/>
  <text x="543" y="318" text-anchor="middle" class="small">9 ETDRS sectors</text>

  <image href="{b64_bg}" x="606" y="242" width="54" height="54"/>
  <rect x="606" y="242" width="54" height="54" fill="none" stroke="#374151" stroke-width="0.9"/>
  <text x="633" y="310" text-anchor="middle" class="small">Global</text>

  <text x="580" y="360" text-anchor="middle" class="math-r">Bag: 20 × 3 × 224 × 224</text>

  <!-- Arrows to Frozen DenseNet-121 -->
  <line x1="668" y1="118" x2="704" y2="176" stroke="#374151" stroke-width="0.9" marker-end="url(#arr)"/>
  <line x1="668" y1="270" x2="704" y2="218" stroke="#374151" stroke-width="0.9" marker-end="url(#arr)"/>

  <!-- Clean flat Frozen DenseNet-121 block (no 3D slop) -->
  <rect x="708" y="122" width="118" height="150" fill="#f3f4f6" stroke="#374151" stroke-width="1.0"/>
  <line x1="708" y1="146" x2="826" y2="146" stroke="#9ca3af" stroke-width="0.7"/>
  <text x="767" y="138" text-anchor="middle" class="small" font-weight="700">FROZEN WEIGHTS</text>
  <text x="767" y="184" text-anchor="middle" class="lbl-b">DenseNet-121</text>
  <text x="767" y="201" text-anchor="middle" class="small">ImageNet-1K</text>
  <text x="767" y="216" text-anchor="middle" class="small">No fine-tuning</text>
  <line x1="722" y1="234" x2="812" y2="234" stroke="#d1d5db" stroke-width="0.7"/>
  <text x="767" y="254" text-anchor="middle" class="math-r">20 × 1024-d</text>

  <!-- Arrow B -> C -->
  <line x1="846" y1="205" x2="862" y2="205" stroke="#374151" stroke-width="1.0" marker-end="url(#arr)"/>

  <!-- ================= PANEL C ================= -->
  <!-- Global Branch -->
  <rect x="886" y="72" width="194" height="66" fill="#ffffff" stroke="#374151" stroke-width="0.9"/>
  <text x="983" y="92" text-anchor="middle" class="lbl-b">Global branch</text>
  <text x="983" y="108" text-anchor="middle" class="small">Concat(RGB, BG) → MLP</text>
  <text x="983" y="125" text-anchor="middle" class="math">g ∈ ℝ</text>

  <!-- Local 9-Sector MIL Branch -->
  <rect x="886" y="168" width="194" height="148" fill="#ffffff" stroke="#374151" stroke-width="0.9"/>
  <text x="983" y="188" text-anchor="middle" class="lbl-b">Local 9-sector MIL branch</text>
  <text x="983" y="203" text-anchor="middle" class="small">ETDRS embeddings + PosEmb</text>

  <!-- Minimalist sector logit ticks -->
  <g transform="translate(904, 214)">
    <rect x="0" y="0" width="12" height="22" fill="#e5e7eb"/>
    <rect x="18" y="0" width="12" height="22" fill="#e5e7eb"/>
    <rect x="36" y="0" width="12" height="22" fill="#c2410c"/>
    <rect x="54" y="0" width="12" height="22" fill="#fb923c"/>
    <rect x="72" y="0" width="12" height="22" fill="#e5e7eb"/>
    <rect x="90" y="0" width="12" height="22" fill="#e5e7eb"/>
    <rect x="108" y="0" width="12" height="22" fill="#e5e7eb"/>
    <rect x="126" y="0" width="12" height="22" fill="#e5e7eb"/>
    <rect x="144" y="0" width="12" height="22" fill="#e5e7eb"/>
  </g>
  <text x="983" y="253" text-anchor="middle" class="math">αᵢ = softmax(sᵢ),  i = 1…9</text>
  <line x1="904" y1="266" x2="1062" y2="266" stroke="#e5e7eb" stroke-width="0.8"/>
  <text x="983" y="286" text-anchor="middle" class="small">Gated MIL aggregation</text>
  <text x="983" y="303" text-anchor="middle" class="math">ℓ = Σ αᵢ sᵢ</text>

  <!-- Fusion node -->
  <circle cx="983" cy="356" r="14" fill="#ffffff" stroke="#111827" stroke-width="1.0"/>
  <text x="983" y="360" text-anchor="middle" class="lbl-b">+</text>
  <line x1="983" y1="316" x2="983" y2="339" stroke="#374151" stroke-width="0.9" marker-end="url(#arr)"/>
  <path d="M 1080 105 L 1102 105 L 1102 356 L 1000 356" fill="none" stroke="#374151" stroke-width="0.9" marker-end="url(#arr)"/>
  <text x="1048" y="376" text-anchor="middle" class="math">z = w_g g + w_ℓ ℓ</text>

  <!-- Connector to Clinical Output -->
  <line x1="1102" y1="205" x2="1126" y2="205" stroke="#374151" stroke-width="0.9" marker-end="url(#arr)"/>

  <!-- Clinical Output (clean Nature-style polar ETDRS + probability) -->
  <text x="1226" y="64" text-anchor="middle" class="lbl-b">Clinical ETDRS output</text>
  <rect x="1136" y="74" width="180" height="36" fill="#fef2f2" stroke="#b91c1c" stroke-width="0.8"/>
  <text x="1226" y="90" text-anchor="middle" class="lbl-b" fill="#991b1b">DR positive (p = 0.99)</text>
  <text x="1226" y="103" text-anchor="middle" class="small">Primary focus: Inner-Temporal</text>

  <!-- Clean 9-sector ETDRS polar map -->
  <g transform="translate(1226, 200)">
    <circle cx="0" cy="0" r="64" fill="#f3f4f6" stroke="#ffffff" stroke-width="1.8"/>
    <path d="M -45.3 -45.3 A 64 64 0 0 0 -45.3 45.3 L -26.9 26.9 A 38 38 0 0 1 -26.9 -26.9 Z" fill="#fed7aa" stroke="#ffffff" stroke-width="1.8"/>
    <circle cx="0" cy="0" r="38" fill="#e5e7eb" stroke="#ffffff" stroke-width="1.8"/>
    <path d="M -26.9 -26.9 A 38 38 0 0 0 -26.9 26.9 L -10.6 10.6 A 15 15 0 0 1 -10.6 -10.6 Z" fill="#c2410c" stroke="#ffffff" stroke-width="1.8"/>
    <circle cx="0" cy="0" r="15" fill="#fb923c" stroke="#ffffff" stroke-width="1.8"/>
    <line x1="-45.3" y1="-45.3" x2="-10.6" y2="-10.6" stroke="#ffffff" stroke-width="1.8"/>
    <line x1="45.3" y1="-45.3" x2="10.6" y2="-10.6" stroke="#ffffff" stroke-width="1.8"/>
    <line x1="-45.3" y1="45.3" x2="-10.6" y2="10.6" stroke="#ffffff" stroke-width="1.8"/>
    <line x1="45.3" y1="45.3" x2="10.6" y2="10.6" stroke="#ffffff" stroke-width="1.8"/>
    <text x="0" y="3" text-anchor="middle" class="small" fill="#ffffff" font-weight="700">C</text>
    <text x="-26" y="3" text-anchor="middle" class="small" fill="#ffffff" font-weight="700">IT</text>
    <text x="26" y="3" text-anchor="middle" class="small">IN</text>
    <text x="0" y="-23" text-anchor="middle" class="small">IS</text>
    <text x="0" y="29" text-anchor="middle" class="small">II</text>
    <text x="-51" y="3" text-anchor="middle" class="small">OT</text>
    <text x="51" y="3" text-anchor="middle" class="small">ON</text>
    <text x="0" y="-48" text-anchor="middle" class="small">OS</text>
    <text x="0" y="54" text-anchor="middle" class="small">OI</text>
  </g>

  <!-- Minimalist relative sector share bars -->
  <g transform="translate(1138, 286)">
    <text x="0" y="8" class="small" font-weight="700">Relative sector share</text>
    <text x="0" y="25" class="small">In-Temp</text>
    <rect x="48" y="17" width="96" height="9" fill="#c2410c"/>
    <text x="148" y="25" class="small">85.6%</text>

    <text x="0" y="42" class="small">Out-Temp</text>
    <rect x="48" y="34" width="18" height="9" fill="#fb923c"/>
    <text x="70" y="42" class="small">10.4%</text>

    <text x="0" y="59" class="small">Central</text>
    <rect x="48" y="51" width="9" height="9" fill="#fed7aa"/>
    <text x="61" y="59" class="small">3.9%</text>

    <text x="0" y="76" class="small">Others (6)</text>
    <rect x="48" y="68" width="2" height="9" fill="#d1d5db"/>
    <text x="54" y="76" class="small">0.1%</text>
  </g>
</svg>'''

svg_path = os.path.join(OUT_DIR, "fig1_architecture.svg")
pdf_path = os.path.join(OUT_DIR, "fig1_architecture.pdf")
png_path = os.path.join(OUT_DIR, "fig1_architecture.png")

with open(svg_path, "w") as f:
    f.write(svg)

subprocess.run(["rsvg-convert", "-f", "pdf", "-o", pdf_path, svg_path], check=True)
subprocess.run(["rsvg-convert", "-w", "2720", "-o", png_path, svg_path], check=True)
print("Generated Nature-style Fig. 1:", pdf_path, png_path)
