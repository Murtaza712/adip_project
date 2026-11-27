# DIP & Graph Construction Engineering Log (`05_Novel_Contribution_ETDRS_VasculoGNN`)

A chronological log of the Digital Image Processing (DIP) and architectural challenges encountered while adapting **VasculoGNN + ETDRS 9-Sector MIL** to the full-resolution APTOS 2019 dataset (`dataset/aptos2019_raw/`), along with the root causes and implemented solutions.

---

## 1. Mixed Camera Resolutions & Black Letterbox Margins
* **Symptom:** Sampling 200 raw scans in `dataset/aptos2019_raw/` showed widths ranging from `640` to `4288` px (median `2416`) and heights from `480` to `2848` px (median `1736`), surrounded by uneven black camera margins. Fixed pixel kernels (`frangi`/`sato` $\sigma$, morphological `disk(k)`) correspond to wildly different physical sizes across cameras.
* **Root Cause:** Pixel-space DIP filters are not scale-invariant across heterogeneous hospital fundus cameras.
* **Solution (`normalize_fov_crop`):** Detect the circular Field of View (`gray > 15`, largest connected component), crop tightly to the FOV bounding box with aspect-preserving square padding, and resize to `1024x1024` (~21× higher pixel area than the `224x224` thumbnails used in `02_Paper_Replication_Zedadra2025/`).

---

## 2. Missing Vessels in Low-Contrast Scans (`VD = 0.17%`–`0.19%`)
* **Symptom:** Early runs extracted `VD = 4.92%` (`Nodes = 776`) on crisp `Stage 0` (`b11dcdcbc8c8`), but collapsed to **`VD = 0.17%` (`Nodes = 92`)** on `Stage 1` (`2a8a9e957a6c`, `green_std = 10.5`) and **`VD = 0.19%` (`Nodes = 104`)** on `Stage 2` (`99e8bf998285`, `green_std = 5.4`), even though vessels were visibly present.
* **Risk:** Systematic shortcut bias—the GNN would learn *"broken/empty vessels = DR"* rather than pathology.
* **Root Cause:** Raw Frangi vesselness scores in low-contrast scans (`p94 = 0.0117` and `0.0126` vs. Stage 0's `0.0336`) fell below the hardcoded `0.02` cutoff floor.
* **Solution:** Normalize each eye's vesselness map by its own 99.5th FOV percentile (`ref_max`) before percentile thresholding, removing scale dependency on raw absolute response.

---

## 3. Fragmented Dotted Vessels & Frangi Junction Dropouts
* **Symptom:** Even after percentile normalization, `Stage 1` (`VD = 1.37%`) and `Stage 2` (`VD = 1.59%`) showed dashed vessel lines broken into small segments (`< 25 px`) that were deleted by area cleanup, while `sigma = 1.0` amplified camera grain on flat scans (`green_std = 5.4`).
* **Root Cause:** Frangi suppresses curvature where vessels bifurcate ($\mathcal{R}_B = |\lambda_1|/|\lambda_2|$ rises at junctions), splitting thin or soft-contrast vascular trees into disconnected pieces.
* **Solution:**
  1. Added mild `(3, 3)` Gaussian pre-smoothing before derivatives.
  2. Switched from `frangi` to **Sato tubeness** (`skimage.filters.sato`, `sigmas=(1.5, 2.3, 3.1, 4.0)`), which preserves vascular junctions.
  3. Applied **hysteresis thresholding** (`p94.5` strong trunk seeds + `p91.5` connected weak extensions) plus `3x3` `MORPH_CLOSE` to bridge 1–2 px breaks.
  4. Result: Consistent `VD = 7.30%–7.73%` across all stages and ~3× faster extraction.

---

## 4. False Optic Disc Rim Arcs & Exudate-Border Loops
* **Symptom:** Zoomed inspection around the optic disc showed fake C-shaped green arcs hugging the bright circular boundary of the optic disc (and loops curling around bright exudate clusters).
* **Root Cause:** Running `sato` directly on `255 - CLAHE` responds to bright-to-dark **step edges** and CLAHE dark halos surrounding bright objects (optic disc and exudate plaques).
* **Solution (`_extract_vessel_skeleton`):**
  1. Clamped bright highlights above the 88th FOV percentile (`np.minimum(green, g_cap)`), flattening bright disc/exudate plateaus without altering dark blood vessels.
  2. Applied a **`23x23` Morphological Black Top-Hat** (`closing - image`) before `CLAHE` + `sato`. Black Top-Hat isolates narrow dark tubular vessels while producing zero response on wide bright-to-dark step edges—eliminating the optic-disc rim arcs while keeping radial vessels exiting the disc intact (`VD = 7.31%–8.25%`, `Df = 1.43–1.46`, `3.4s–8.5s` per image).

---

## 5. False Exudates on Healthy Scans (`EX = 58`) & Missed Lesions on Dim/Flat Scans
* **Symptom:**
  * Healthy `Stage 0` initially reported **`EX = 58`** (false yellow detections around the optic disc, vessel sheen, and outer FOV border).
  * Conversely, fixed RGB cutoffs (`red > 155, green > 125`) missed central exudates on dimmer scans (`green_mean = 59.5`), and Black Top-Hat on un-equalized `green` missed microaneurysms on flat scans (`btop p99 = 5.0–6.0` on Stages 1–2 vs. `21.0` on Stage 0).
* **Solution (`_extract_lesions`):**
  * **Border & Disc Suppression:** Eroded the lesion mask (`25x25` ellipse) away from camera rim vignettes, masked the optic disc via `find_disc` + `81x81` bright-blob dilation, and masked vessels with an `11x11` dilation.
  * **Exudates (`EX`):** Computed `19x19` White Top-Hat on raw `green` with an **exposure-relative threshold** (`th_w = max(25.0, 0.38 * g_med)` and `green > 1.35 * g_med`, `red > green`, `red - blue > 40`).
  * **Microaneurysms (`MA`):** Ran `13x13` Black Top-Hat on **CLAHE** (`> 25`, area `5–140 px`, compact aspect ratio `<= 2.2`).

---

## 6. Fovea Localization Drift on High-Res & Lesioned Scans
* **Symptom:** Running [`etdrs_grid.py`](file:///run/media/murtaza/linux_drive/uni_stuff_git/sem_5/Adip/adip%20project/04_Novel_Contribution_RegionPanel/code/etdrs_grid.py)'s `find_fovea` directly at `1024x1024` misplaced the ETDRS ring center on `Stage 1` `(663, 605)`, `Stage 3` `(507, 694)`, and `Stage 4` `(321, 566)`.
* **Root Cause:** `find_fovea`'s `(25, 25)` Gaussian blur was tuned for `224x224` images (too small at `1024x1024`), and it did not use optic-disc coordinates—so peripheral dark camera shading or dark hemorrhages beat the macula. In addition, peripheral nodes outside `0.95 * f_r` defaulted to Sector `0 (central)`.
* **Solution (`_find_fovea_anatomical` & `_assign_sector`):**
  * Downscaled to `256x256` for landmark localization, removed slow vignette shading with a `(61, 61)` Gaussian background subtraction, and anchored the search around `~2.8 * disc_diameter` opposite the detected optic disc (`Stage 1` snapped to `(404, 540)`, `Stage 4` to `(584, 588)`).
  * Updated `_assign_sector` fallback to map peripheral nodes outside `0.95 * f_r` to their nearest outer quadrant (`5..8`) rather than `0`.
  * *Known Edge Cases:* Severe central camera lens glare (e.g., `ea05c22d92e9`) or very low-contrast maculae with dark superior shadows (e.g., `55fd453001cc`) can still slightly pull the fovea estimate.

---

## 7. Graph Partitioning Order (9 Cropped Graphs vs. Intact Graph + 9-Sector Pooling)
* **Design Challenge:** Cropping the fundus into 9 ETDRS images *before* graph extraction would sever continuous vessels at sector lines (creating artificial $C_n = 1$ endpoints) and produce empty graphs in the avascular fovea (`Sector 0`).
* **Solution (`ETDRSVasculoGATv2MIL`):** Build **one intact whole-eye heterogeneous graph** (vessel nodes + explicit MA/EX lesion nodes + spatial vessel-lesion edges), tag each node with `sector_id ∈ {0..8}`, run 2-layer `GATv2Conv` message passing across the intact tree, and pool node embeddings by sector into a `(Batch, 9, H)` tensor for MIL pooling (`max`, `mean`, or `attention`).

---

## 8. Clinical Grader Noise in Multi-Stage Labels (`Stage 1` vs. `Stage 2`)
* **Observation:** Visual review of `Stage 1` (`c8fc0df22999`) revealed subtle macular drusen / pale flecks resembling Stage 2 borderline grading—a known characteristic of multi-hospital screening datasets like APTOS 2019.
* **Alignment with Project Scope:** Focusing on **Binary DR (`0` Normal vs. `1–4` DR+)** per Dr. Imran Naseem's directive merges Stages 1–4 cleanly into the positive class and removes borderline Stage 1/2 ambiguity while establishing our baseline before any multi-stage extension.
