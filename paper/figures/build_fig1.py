import os, io, base64, math, subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw

OUT_DIR = "/home/faraz/Projects/adip/paper/figures"
IMG_PATH = "/home/faraz/Projects/adip/dataset/IDRiD/A. Segmentation/1. Original Images/a. Training Set/IDRiD_01.jpg"

# 1. Load & square-crop fundus image around retinal FOV
bgr = cv2.imread(IMG_PATH)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
ys, xs = np.where(gray > 15)
y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
crop = rgb[y0:y1, x0:x1]
h, w = crop.shape[:2]
s = max(h, w)
sq = np.zeros((s, s, 3), dtype=np.uint8)
oy, ox = (s - h) // 2, (s - w) // 2
sq[oy:oy+h, ox:ox+w] = crop
sq = cv2.resize(sq, (512, 512), interpolation=cv2.INTER_AREA)

# Known approximate anatomical landmarks for IDRiD_01 in 512x512 square:
# Optic disc on right, fovea near center-left
fov_x, fov_y = 228, 268
od_x, od_y = 398, 250

def to_b64(img_rgb):
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def ben_graham(img_rgb, sigma=18):
    blur = cv2.GaussianBlur(img_rgb, (0, 0), sigma)
    bg = cv2.addWeighted(img_rgb, 4.0, blur, -4.0, 128.0)
    # Re-apply circular mask
    mask = (cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) > 12).astype(np.uint8)
    bg[mask == 0] = 0
    return bg

# Asset 1: Raw fundus with Fovea (+) and Optic Disc (O) + axis
img1 = sq.copy()
# Dashed Fovea-OD axis
for t in np.linspace(0, 1, 18):
    if int(t * 18) % 2 == 0:
        px = int(fov_x + t * (od_x - fov_x))
        py = int(fov_y + t * (od_y - fov_y))
        cv2.circle(img1, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)
# Optic disc circle (cyan)
cv2.circle(img1, (od_x, od_y), 34, (0, 229, 255), 4, cv2.LINE_AA)
cv2.circle(img1, (od_x, od_y), 5, (0, 229, 255), -1, cv2.LINE_AA)
# Fovea crosshair (bright green)
cv2.line(img1, (fov_x - 18, fov_y), (fov_x + 18, fov_y), (57, 255, 20), 5, cv2.LINE_AA)
cv2.line(img1, (fov_x, fov_y - 18), (fov_x, fov_y + 18), (57, 255, 20), 5, cv2.LINE_AA)
b64_raw = to_b64(img1)

# Asset 2: OD-Canonicalized 9-Sector ETDRS Grid overlay
img2 = sq.copy()
overlay = img2.copy()
r1, r2, r3 = 44, 120, 205
cv2.circle(overlay, (fov_x, fov_y), r1, (255, 235, 59), 3, cv2.LINE_AA)
cv2.circle(overlay, (fov_x, fov_y), r2, (255, 235, 59), 3, cv2.LINE_AA)
cv2.circle(overlay, (fov_x, fov_y), r3, (255, 235, 59), 3, cv2.LINE_AA)
for deg in [45, 135, 225, 315]:
    rad = math.radians(deg)
    x_in = int(fov_x + r1 * math.cos(rad))
    y_in = int(fov_y + r1 * math.sin(rad))
    x_out = int(fov_x + r3 * math.cos(rad))
    y_out = int(fov_y + r3 * math.sin(rad))
    cv2.line(overlay, (x_in, y_in), (x_out, y_out), (255, 235, 59), 3, cv2.LINE_AA)
# Arrow pointing from fovea to OD (Nasal canonical axis)
cv2.arrowedLine(overlay, (fov_x + 8, fov_y), (od_x - 16, od_y), (0, 229, 255), 4, cv2.LINE_AA, tipLength=0.14)
cv2.circle(overlay, (fov_x, fov_y), 6, (57, 255, 20), -1, cv2.LINE_AA)
img2 = cv2.addWeighted(overlay, 0.9, img2, 0.1, 0)
b64_etdrs = to_b64(img2)

# Asset 3: Real RGB & Ben Graham local crops + global
bg_sq = ben_graham(sq)
def crop_patch(img, cx, cy, half=72):
    x1, y1 = max(0, cx - half), max(0, cy - half)
    x2, y2 = min(512, cx + half), min(512, cy + half)
    return cv2.resize(img[y1:y2, x1:x2], (128, 128), interpolation=cv2.INTER_AREA)

b64_rgb_c1 = to_b64(crop_patch(sq, fov_x, fov_y, 65))
b64_rgb_c2 = to_b64(crop_patch(sq, fov_x - 85, fov_y, 75))
b64_rgb_c3 = to_b64(crop_patch(sq, fov_x, fov_y - 95, 75))
b64_rgb_gl = to_b64(cv2.resize(sq, (128, 128), interpolation=cv2.INTER_AREA))

b64_bg_c1 = to_b64(crop_patch(bg_sq, fov_x, fov_y, 65))
b64_bg_c2 = to_b64(crop_patch(bg_sq, fov_x - 85, fov_y, 75))
b64_bg_c3 = to_b64(crop_patch(bg_sq, fov_x, fov_y - 95, 75))
b64_bg_gl = to_b64(cv2.resize(bg_sq, (128, 128), interpolation=cv2.INTER_AREA))

# Build publication-grade SVG (1420 x 510)
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1420" height="510" viewBox="0 0 1420 510">
  <defs>
    <style>
      .title {{ font-family: "DejaVu Sans", Helvetica, Arial, sans-serif; font-size: 13px; font-weight: 700; fill: #0f172a; }}
      .sub {{ font-family: "DejaVu Sans", Helvetica, Arial, sans-serif; font-size: 10.5px; font-weight: 500; fill: #475569; }}
      .tiny {{ font-family: "DejaVu Sans", Helvetica, Arial, sans-serif; font-size: 9.5px; font-weight: 600; fill: #334155; }}
      .badge-txt {{ font-family: "DejaVu Sans", Helvetica, Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #ffffff; }}
      .mono {{ font-family: "DejaVu Sans Mono", monospace; font-size: 9.5px; font-weight: 700; fill: #1e293b; }}
      .white-lbl {{ font-family: "DejaVu Sans", Helvetica, Arial, sans-serif; font-size: 10px; font-weight: 700; fill: #ffffff; }}
    </style>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#334155"/>
    </marker>
    <marker id="arrow-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1d4ed8"/>
    </marker>
    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0f766e"/>
    </marker>
    <clipPath id="clip-raw"><rect x="30" y="92" width="176" height="176" rx="10"/></clipPath>
    <clipPath id="clip-etdrs"><rect x="266" y="92" width="184" height="184" rx="10"/></clipPath>
    <filter id="shadow" x="-6%" y="-6%" width="114%" height="114%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.10"/>
    </filter>
  </defs>

  <!-- Clean white background -->
  <rect width="1420" height="510" fill="#ffffff"/>

  <!-- ================= STAGE 1: INPUT & LANDMARKS ================= -->
  <rect x="16" y="18" width="206" height="474" rx="14" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <circle cx="38" cy="42" r="12" fill="#1e293b"/>
  <text x="38" y="46" text-anchor="middle" class="badge-txt">1</text>
  <text x="58" y="41" class="title">Landmark Anchor</text>
  <text x="58" y="55" class="sub">Fovea &amp; Optic Disc</text>

  <!-- Real Fundus Thumbnail -->
  <image href="{b64_raw}" x="30" y="92" width="176" height="176" clip-path="url(#clip-raw)"/>
  <rect x="30" y="92" width="176" height="176" rx="10" fill="none" stroke="#94a3b8" stroke-width="1.2"/>
  <!-- Legend pills -->
  <rect x="34" y="276" width="80" height="20" rx="5" fill="#ecfdf5" stroke="#10b981" stroke-width="0.9"/>
  <text x="74" y="290" text-anchor="middle" class="tiny" fill="#047857">+ Fovea</text>
  <rect x="122" y="276" width="84" height="20" rx="5" fill="#ecfeff" stroke="#06b6d4" stroke-width="0.9"/>
  <text x="164" y="290" text-anchor="middle" class="tiny" fill="#0e7490">O Optic Disc</text>

  <!-- Compact 3D ResNet-18 Heatmap Encoder Graphic -->
  <g transform="translate(46, 326)" filter="url(#shadow)">
    <!-- 3D stacked conv layers -->
    <polygon points="0,16 14,4 14,56 0,68" fill="#1d4ed8" opacity="0.85"/>
    <rect x="14" y="4" width="12" height="52" fill="#3b82f6"/>
    <polygon points="32,20 44,10 44,50 32,60" fill="#2563eb" opacity="0.88"/>
    <rect x="44" y="10" width="12" height="40" fill="#60a5fa"/>
    <polygon points="62,24 72,16 72,44 62,52" fill="#3b82f6" opacity="0.9"/>
    <rect x="72" y="16" width="12" height="28" fill="#93c5fd"/>
    <!-- Output 2-ch heatmap -->
    <rect x="96" y="14" width="32" height="32" rx="4" fill="#0f172a" stroke="#38bdf8" stroke-width="1.2"/>
    <circle cx="107" cy="31" r="4.5" fill="#4ade80" opacity="0.9"/>
    <circle cx="120" cy="28" r="5" fill="#22d3ee" opacity="0.85"/>
    <line x1="84" y1="30" x2="94" y2="30" stroke="#334155" stroke-width="1.5"/>
  </g>
  <text x="119" y="418" text-anchor="middle" class="title" font-size="11.5">ResNet-18 Locator</text>
  <text x="119" y="434" text-anchor="middle" class="sub">2-ch Spatial Soft-Argmax</text>
  <text x="119" y="452" text-anchor="middle" class="mono">IDRiD: 3.09% / 1.90%</text>
  <text x="119" y="467" text-anchor="middle" class="mono">GAMMA: 2.98% / 2.13%</text>

  <!-- Arrow 1 -> 2 -->
  <path d="M 222 182 C 238 182, 240 182, 256 182" fill="none" stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- ================= STAGE 2: OD-CANONICALIZED ETDRS ================= -->
  <rect x="252" y="18" width="214" height="474" rx="14" fill="#f0fdfa" stroke="#99f6e4" stroke-width="1.2"/>
  <circle cx="274" cy="42" r="12" fill="#0f766e"/>
  <text x="274" y="46" text-anchor="middle" class="badge-txt">2</text>
  <text x="294" y="41" class="title">OD-Canonicalized</text>
  <text x="294" y="55" class="sub">9-Sector ETDRS Grid</text>

  <!-- Real ETDRS Overlay Image -->
  <image href="{b64_etdrs}" x="266" y="92" width="184" height="184" clip-path="url(#clip-etdrs)"/>
  <rect x="266" y="92" width="184" height="184" rx="10" fill="none" stroke="#0f766e" stroke-width="1.3"/>

  <!-- Canonicalization explanation card -->
  <rect x="266" y="294" width="184" height="182" rx="10" fill="#ffffff" stroke="#ccfbf1" stroke-width="1.2" filter="url(#shadow)"/>
  <text x="358" y="315" text-anchor="middle" class="title" font-size="11.5" fill="#0f766e">Anatomical Invariance</text>

  <!-- Mini vector schematic of Fovea-OD canonical frame -->
  <g transform="translate(350, 372)">
    <circle cx="0" cy="0" r="34" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.2"/>
    <circle cx="0" cy="0" r="20" fill="none" stroke="#0d9488" stroke-width="1"/>
    <circle cx="0" cy="0" r="8" fill="#ccfbf1" stroke="#0f766e" stroke-width="1"/>
    <line x1="-24" y1="-24" x2="-5.7" y2="-5.7" stroke="#0d9488" stroke-width="0.9"/>
    <line x1="24" y1="-24" x2="5.7" y2="-5.7" stroke="#0d9488" stroke-width="0.9"/>
    <line x1="-24" y1="24" x2="-5.7" y2="5.7" stroke="#0d9488" stroke-width="0.9"/>
    <line x1="24" y1="24" x2="5.7" y2="5.7" stroke="#0d9488" stroke-width="0.9"/>
    <!-- Nasal -> OD arrow -->
    <line x1="0" y1="0" x2="44" y2="0" stroke="#0284c7" stroke-width="1.8" marker-end="url(#arrow-blue)"/>
    <text x="0" y="-39" text-anchor="middle" class="tiny">Sup</text>
    <text x="0" y="46" text-anchor="middle" class="tiny">Inf</text>
    <text x="-52" y="3" text-anchor="middle" class="tiny">Temp</text>
    <text x="72" y="3" text-anchor="middle" class="tiny" fill="#0369a1">Nasal</text>
    <text x="72" y="14" text-anchor="middle" class="tiny" fill="#0369a1">(OD)</text>
  </g>
  <text x="358" y="446" text-anchor="middle" class="sub">Left/Right Mirror + Rotation</text>
  <text x="358" y="462" text-anchor="middle" class="tiny" fill="#0f766e">Unmasked Squares (0% Dead Pad)</text>

  <!-- Arrow 2 -> 3 -->
  <path d="M 466 182 C 480 182, 482 182, 496 182" fill="none" stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- ================= STAGE 3: DUAL-VIEW 20-CROP EXTRACTION ================= -->
  <rect x="492" y="18" width="212" height="474" rx="14" fill="#fffbeb" stroke="#fde68a" stroke-width="1.2"/>
  <circle cx="514" cy="42" r="12" fill="#b45309"/>
  <text x="514" y="46" text-anchor="middle" class="badge-txt">3</text>
  <text x="534" y="41" class="title">Dual-View 20 Crops</text>
  <text x="534" y="55" class="sub">9 ETDRS + 1 Global × 2</text>

  <!-- RGB Stream -->
  <text x="512" y="92" class="title" font-size="11" fill="#92400e">RGB Stream (10 views)</text>
  <g filter="url(#shadow)">
    <image href="{b64_rgb_c3}" x="512" y="102" width="64" height="64"/>
    <rect x="512" y="102" width="64" height="64" fill="none" stroke="#ffffff" stroke-width="1.5"/>
    <image href="{b64_rgb_c2}" x="532" y="114" width="64" height="64"/>
    <rect x="532" y="114" width="64" height="64" fill="none" stroke="#ffffff" stroke-width="1.5"/>
    <image href="{b64_rgb_c1}" x="552" y="126" width="64" height="64"/>
    <rect x="552" y="126" width="64" height="64" fill="none" stroke="#f59e0b" stroke-width="2"/>
  </g>
  <text x="562" y="206" text-anchor="middle" class="tiny">9 Local ETDRS</text>

  <!-- Global RGB -->
  <g filter="url(#shadow)">
    <image href="{b64_rgb_gl}" x="628" y="118" width="62" height="62"/>
    <rect x="628" y="118" width="62" height="62" fill="none" stroke="#1d4ed8" stroke-width="2"/>
  </g>
  <text x="659" y="196" text-anchor="middle" class="tiny" fill="#1d4ed8">Global</text>

  <!-- Ben Graham Stream -->
  <text x="512" y="256" class="title" font-size="11" fill="#92400e">Ben Graham (10 views)</text>
  <g filter="url(#shadow)">
    <image href="{b64_bg_c3}" x="512" y="266" width="64" height="64"/>
    <rect x="512" y="266" width="64" height="64" fill="none" stroke="#ffffff" stroke-width="1.5"/>
    <image href="{b64_bg_c2}" x="532" y="278" width="64" height="64"/>
    <rect x="532" y="278" width="64" height="64" fill="none" stroke="#ffffff" stroke-width="1.5"/>
    <image href="{b64_bg_c1}" x="552" y="290" width="64" height="64"/>
    <rect x="552" y="290" width="64" height="64" fill="none" stroke="#f59e0b" stroke-width="2"/>
  </g>
  <text x="562" y="370" text-anchor="middle" class="tiny">9 Local ETDRS</text>

  <!-- Global BG -->
  <g filter="url(#shadow)">
    <image href="{b64_bg_gl}" x="628" y="282" width="62" height="62"/>
    <rect x="628" y="282" width="62" height="62" fill="none" stroke="#1d4ed8" stroke-width="2"/>
  </g>
  <text x="659" y="360" text-anchor="middle" class="tiny" fill="#1d4ed8">Global</text>

  <!-- Tensor summary pill -->
  <rect x="510" y="410" width="176" height="54" rx="8" fill="#ffffff" stroke="#fcd34d" stroke-width="1.1"/>
  <text x="598" y="431" text-anchor="middle" class="mono">Input Bag: 20 x 3 x 224 x 224</text>
  <text x="598" y="450" text-anchor="middle" class="sub">High-res lesion detail preserved</text>

  <!-- Arrow 3 -> 4 -->
  <path d="M 704 240 C 718 240, 720 240, 736 240" fill="none" stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- ================= STAGE 4: FROZEN BACKBONE & GLOBAL-LOCAL MIL ================= -->
  <rect x="732" y="18" width="386" height="474" rx="14" fill="#eff6ff" stroke="#bfdbfe" stroke-width="1.2"/>
  <circle cx="754" cy="42" r="12" fill="#1d4ed8"/>
  <text x="754" y="46" text-anchor="middle" class="badge-txt">4</text>
  <text x="774" y="41" class="title">Frozen Backbone &amp; Global–Local MIL</text>
  <text x="774" y="55" class="sub">Zero Backbone Fine-Tuning • Inductive Inference</text>

  <!-- 3D Frozen DenseNet-121 Block -->
  <g transform="translate(752, 148)" filter="url(#shadow)">
    <polygon points="0,18 18,0 18,162 0,180" fill="#1e3a8a"/>
    <rect x="18" y="0" width="68" height="162" rx="4" fill="#1d4ed8"/>
    <!-- Lock icon (vector) -->
    <g transform="translate(41, 22)">
      <path d="M 4 10 V 6 A 7 7 0 0 1 18 6 V 10" fill="none" stroke="#fde047" stroke-width="2.5"/>
      <rect x="1" y="10" width="20" height="15" rx="3" fill="#fde047"/>
      <circle cx="11" cy="17.5" r="2.2" fill="#1e3a8a"/>
    </g>
    <text x="52" y="68" text-anchor="middle" class="white-lbl" font-size="11">100%</text>
    <text x="52" y="83" text-anchor="middle" class="white-lbl" font-size="11">FROZEN</text>
    <text x="52" y="108" text-anchor="middle" class="white-lbl" font-size="10">DenseNet</text>
    <text x="52" y="122" text-anchor="middle" class="white-lbl" font-size="10">-121</text>
    <text x="52" y="146" text-anchor="middle" class="white-lbl" font-size="9" opacity="0.88">ImageNet</text>
  </g>
  <text x="798" y="352" text-anchor="middle" class="mono">20 x 1024-d</text>
  <text x="798" y="368" text-anchor="middle" class="sub">Shared Extractor</text>

  <!-- Split paths from DenseNet to Global & Local MIL -->
  <path d="M 838 190 C 864 190, 864 132, 892 132" fill="none" stroke="#1d4ed8" stroke-width="2" marker-end="url(#arrow-blue)"/>
  <path d="M 838 268 C 864 268, 864 316, 892 316" fill="none" stroke="#0f766e" stroke-width="2" marker-end="url(#arrow-teal)"/>

  <!-- Global Branch Card -->
  <rect x="896" y="90" width="198" height="84" rx="10" fill="#ffffff" stroke="#3b82f6" stroke-width="1.4" filter="url(#shadow)"/>
  <text x="995" y="112" text-anchor="middle" class="title" font-size="11.5" fill="#1d4ed8">Global Context Branch</text>
  <text x="995" y="130" text-anchor="middle" class="sub">RGB + Ben Graham Full Retina</text>
  <rect x="922" y="140" width="146" height="22" rx="5" fill="#dbeafe"/>
  <text x="995" y="155" text-anchor="middle" class="mono" fill="#1e40af">MLP -> Global Logit g</text>

  <!-- Local 9-Sector MIL Branch Card -->
  <rect x="896" y="218" width="198" height="196" rx="10" fill="#ffffff" stroke="#0d9488" stroke-width="1.4" filter="url(#shadow)"/>
  <text x="995" y="240" text-anchor="middle" class="title" font-size="11.5" fill="#0f766e">Local 9-Sector MIL Branch</text>
  <text x="995" y="256" text-anchor="middle" class="sub">9 ETDRS Embeddings + PosEmb</text>

  <!-- 9 mini sector bars representing sector logits & attention -->
  <g transform="translate(914, 272)">
    <rect x="0" y="0" width="14" height="32" rx="2" fill="#e2e8f0"/>
    <rect x="18" y="0" width="14" height="32" rx="2" fill="#e2e8f0"/>
    <rect x="36" y="0" width="14" height="32" rx="2" fill="#ef4444"/>
    <rect x="54" y="0" width="14" height="32" rx="2" fill="#f97316"/>
    <rect x="72" y="0" width="14" height="32" rx="2" fill="#e2e8f0"/>
    <rect x="90" y="0" width="14" height="32" rx="2" fill="#e2e8f0"/>
    <rect x="108" y="0" width="14" height="32" rx="2" fill="#e2e8f0"/>
    <rect x="126" y="0" width="14" height="32" rx="2" fill="#e2e8f0"/>
    <rect x="144" y="0" width="14" height="32" rx="2" fill="#e2e8f0"/>
    <text x="79" y="46" text-anchor="middle" class="mono">s1 ... s9 (Sector Logits)</text>
  </g>
  <rect x="914" y="330" width="162" height="26" rx="6" fill="#ccfbf1"/>
  <text x="995" y="347" text-anchor="middle" class="mono" fill="#115e59">Attention Gate: a = softmax(s)</text>
  <rect x="914" y="366" width="162" height="34" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1"/>
  <text x="995" y="381" text-anchor="middle" class="tiny" fill="#0f766e">Gated Local MIL Pooling</text>
  <text x="995" y="394" text-anchor="middle" class="mono">Local Logit l = Sum(a_i * s_i)</text>

  <!-- Fusion Node (+) -->
  <circle cx="972" cy="454" r="16" fill="#1e293b" filter="url(#shadow)"/>
  <text x="972" y="460" text-anchor="middle" class="white-lbl" font-size="15">+</text>
  <text x="996" y="458" class="mono">z = w_g·g + w_l·l</text>
  <path d="M 1094 132 C 1108 132, 1108 434, 988 446" fill="none" stroke="#1d4ed8" stroke-width="1.5" stroke-dasharray="4,3"/>
  <line x1="972" y1="414" x2="972" y2="436" stroke="#0f766e" stroke-width="1.8" marker-end="url(#arrow-teal)"/>

  <!-- Arrow 4 -> 5 -->
  <path d="M 1118 240 C 1132 240, 1134 240, 1148 240" fill="none" stroke="#334155" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- ================= STAGE 5: CLINICAL OUTPUT ================= -->
  <rect x="1144" y="18" width="260" height="474" rx="14" fill="#fef2f2" stroke="#fecaca" stroke-width="1.2"/>
  <circle cx="1166" cy="42" r="12" fill="#b91c1c"/>
  <text x="1166" y="46" text-anchor="middle" class="badge-txt">5</text>
  <text x="1186" y="41" class="title">Clinical Output</text>
  <text x="1186" y="55" class="sub">Diagnosis + ETDRS Report</text>

  <!-- DR Probability Badge -->
  <rect x="1162" y="76" width="224" height="52" rx="10" fill="#991b1b" filter="url(#shadow)"/>
  <text x="1274" y="98" text-anchor="middle" class="white-lbl" font-size="12.5">DR POSITIVE  (p = 0.99)</text>
  <text x="1274" y="116" text-anchor="middle" class="white-lbl" font-size="9.5" opacity="0.9">Primary Focus: Inner-Temporal</text>

  <!-- Vector 9-Sector ETDRS Clinical Heatmap -->
  <rect x="1162" y="142" width="224" height="196" rx="10" fill="#ffffff" stroke="#fecaca" stroke-width="1.1" filter="url(#shadow)"/>
  <text x="1274" y="162" text-anchor="middle" class="title" font-size="11">9-Sector ETDRS Heatmap</text>
  <g transform="translate(1274, 248)">
    <!-- Outer ring (4 sectors) -->
    <circle cx="0" cy="0" r="68" fill="#e2e8f0" stroke="#ffffff" stroke-width="2"/>
    <!-- Outer-Temp slightly warm -->
    <path d="M -48.1 -48.1 A 68 68 0 0 0 -48.1 48.1 L -28.3 28.3 A 40 40 0 0 1 -28.3 -28.3 Z" fill="#fdba74" stroke="#ffffff" stroke-width="2"/>
    <!-- Inner ring (4 sectors) -->
    <circle cx="0" cy="0" r="40" fill="#cbd5e1" stroke="#ffffff" stroke-width="2"/>
    <!-- Inner-Temp HOT RED -->
    <path d="M -28.3 -28.3 A 40 40 0 0 0 -28.3 28.3 L -11.3 11.3 A 16 16 0 0 1 -11.3 -11.3 Z" fill="#dc2626" stroke="#ffffff" stroke-width="2"/>
    <!-- Central ring (warm amber) -->
    <circle cx="0" cy="0" r="16" fill="#f97316" stroke="#ffffff" stroke-width="2"/>
    <!-- Radial lines -->
    <line x1="-48.1" y1="-48.1" x2="-11.3" y2="-11.3" stroke="#ffffff" stroke-width="2"/>
    <line x1="48.1" y1="-48.1" x2="11.3" y2="-11.3" stroke="#ffffff" stroke-width="2"/>
    <line x1="-48.1" y1="48.1" x2="-11.3" y2="11.3" stroke="#ffffff" stroke-width="2"/>
    <line x1="48.1" y1="48.1" x2="11.3" y2="11.3" stroke="#ffffff" stroke-width="2"/>
    <!-- Labels -->
    <text x="0" y="3" text-anchor="middle" class="white-lbl" font-size="8.5">C</text>
    <text x="-27" y="3" text-anchor="middle" class="white-lbl" font-size="8.5">IT</text>
    <text x="27" y="3" text-anchor="middle" class="tiny" font-size="8.5">IN</text>
    <text x="0" y="-25" text-anchor="middle" class="tiny" font-size="8.5">IS</text>
    <text x="0" y="31" text-anchor="middle" class="tiny" font-size="8.5">II</text>
    <text x="-54" y="3" text-anchor="middle" class="tiny" font-size="8.5">OT</text>
    <text x="54" y="3" text-anchor="middle" class="tiny" font-size="8.5">ON</text>
    <text x="0" y="-51" text-anchor="middle" class="tiny" font-size="8.5">OS</text>
    <text x="0" y="58" text-anchor="middle" class="tiny" font-size="8.5">OI</text>
  </g>

  <!-- Mini Relative Sector Share Bars -->
  <rect x="1162" y="350" width="224" height="126" rx="10" fill="#ffffff" stroke="#fecaca" stroke-width="1.1" filter="url(#shadow)"/>
  <text x="1274" y="370" text-anchor="middle" class="tiny" font-size="9.5">Relative Sector Share (Sum = 100%)</text>
  <g transform="translate(1174, 382)">
    <text x="0" y="10" class="tiny">In-Temp</text>
    <rect x="56" y="1" width="118" height="11" rx="3" fill="#dc2626"/>
    <text x="179" y="10" class="mono" font-size="8.5">85.6%</text>

    <text x="0" y="30" class="tiny">Out-Temp</text>
    <rect x="56" y="21" width="26" height="11" rx="3" fill="#f97316"/>
    <text x="87" y="30" class="mono" font-size="8.5">10.4%</text>

    <text x="0" y="50" class="tiny">Central</text>
    <rect x="56" y="41" width="12" height="11" rx="3" fill="#fb923c"/>
    <text x="73" y="50" class="mono" font-size="8.5">3.9%</text>

    <text x="0" y="70" class="tiny">Others (6)</text>
    <rect x="56" y="61" width="3" height="11" rx="1.5" fill="#cbd5e1"/>
    <text x="64" y="70" class="mono" font-size="8.5">0.1%</text>
  </g>
</svg>'''

svg_path = os.path.join(OUT_DIR, "fig1_architecture.svg")
pdf_path = os.path.join(OUT_DIR, "fig1_architecture.pdf")
png_path = os.path.join(OUT_DIR, "fig1_architecture.png")

with open(svg_path, "w") as f:
    f.write(svg)

subprocess.run(["rsvg-convert", "-f", "pdf", "-o", pdf_path, svg_path], check=True)
subprocess.run(["rsvg-convert", "-w", "2840", "-o", png_path, svg_path], check=True)
print("Generated:", svg_path, pdf_path, png_path)
