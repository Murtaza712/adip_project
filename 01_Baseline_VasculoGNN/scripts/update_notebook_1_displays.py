"""
Updates 00_Baseline_VasculoGNN/notebooks/01_dataset_audit_and_dr_filtering.ipynb to replace raw ASCII print statements with clean Pandas DataFrame displays.
"""

import nbformat as nbf
import json

path = "00_Baseline_VasculoGNN/notebooks/01_dataset_audit_and_dr_filtering.ipynb"
with open(path, "r", encoding="utf-8") as f:
    nb = nbf.read(f, as_version=4)

# 1. Update Cell 6 (Post-Blacklist output)
cell_6_src = "".join(nb.cells[6]["source"])
old_c6_tail = """filtered_df = df[df["stage"] >= 0].copy()
print("\\nClinically Filtered Images by Stage (Post-Blacklist):")
print(filtered_df["stage"].value_counts().sort_index())
print(f"Total Clinically Validated Images: {len(filtered_df)}")"""

new_c6_tail = """filtered_df = df[df["stage"] >= 0].copy()

stage_map = {0: "Normal Control (Pristine)", 1: "Mild NPDR", 2: "Moderate NPDR", 3: "Severe NPDR", 4: "Proliferative DR"}
df_stage_summary = filtered_df["stage"].value_counts().sort_index().reset_index()
df_stage_summary.columns = ["Stage", "Image Count"]
df_stage_summary["Clinical Diagnosis"] = df_stage_summary["Stage"].map(stage_map)

print(f"Total Clinically Validated Images (Post-Blacklist): {len(filtered_df)}")
display(df_stage_summary[["Stage", "Clinical Diagnosis", "Image Count"]])"""

if old_c6_tail in cell_6_src:
    nb.cells[6]["source"] = cell_6_src.replace(old_c6_tail, new_c6_tail)
    print("[OK] Updated Cell 6 in Notebook 1.")

# 2. Update Cell 10 (IQA summary & defect breakdown)
cell_10_src = "".join(nb.cells[10]["source"])
old_c10_tail = """print("\\n" + "="*50)
print(f"Total Verified Images: {len(verified_df)}")
print(f"Clinically Passed:     {len(clean_df)} ({100 - drop_rate:.1f}%)")
print(f"Ungradable / Dropped:  {dropped_count} ({drop_rate:.1f}%)")
print("="*50)

print("\\nRejection Breakdown by Defect Type:")
print(verified_df[~verified_df["iqa_pass"]]["iqa_reason"].value_counts().head(10))

print("\\nFinal Stage Distribution after Full Quality Curation:")
print(clean_df["stage"].value_counts().sort_index())"""

new_c10_tail = """df_iqa_summary = pd.DataFrame([
    {"Cohort Metric": "Total Verified Scans", "Count": len(verified_df), "Percentage": "100.0%"},
    {"Cohort Metric": "Clinically Passed (Diagnostic Quality)", "Count": len(clean_df), "Percentage": f"{100 - drop_rate:.1f}%"},
    {"Cohort Metric": "Ungradable / Dropped Scans", "Count": dropped_count, "Percentage": f"{drop_rate:.1f}%"}
])
display(df_iqa_summary)

df_reasons = verified_df[~verified_df["iqa_pass"]]["iqa_reason"].value_counts().head(10).reset_index()
df_reasons.columns = ["Clinical Defect Reason", "Dropped Count"]
display(df_reasons)

stage_map = {0: "Normal Control (Pristine)", 1: "Mild NPDR", 2: "Moderate NPDR", 3: "Severe NPDR", 4: "Proliferative DR"}
df_final_stages = clean_df["stage"].value_counts().sort_index().reset_index()
df_final_stages.columns = ["Stage", "Curated Count"]
df_final_stages["Clinical Classification"] = df_final_stages["Stage"].map(stage_map)
display(df_final_stages[["Stage", "Clinical Classification", "Curated Count"]])"""

if old_c10_tail in cell_10_src:
    nb.cells[10]["source"] = cell_10_src.replace(old_c10_tail, new_c10_tail)
    print("[OK] Updated Cell 10 in Notebook 1.")

# 3. Update Cell 14 (Channel dynamic range)
cell_14_src = "".join(nb.cells[14]["source"])
old_c14_tail = """# Print numerical confirmation
print(f"Image Dimensions: {img_bgr.shape[1]}x{img_bgr.shape[0]} px")
print(f"Red Channel Dynamic Range:   Min={np.min(red_ch)}, Max={np.max(red_ch)}")
print(f"Green Channel Dynamic Range: Min={np.min(green_ch)}, Max={np.max(green_ch)}")
print(f"Blue Channel Dynamic Range:  Min={np.min(blue_ch)}, Max={np.max(blue_ch)}")"""

new_c14_tail = """df_ch_stats = pd.DataFrame([
    {"Channel": "Red Channel (λ > 620nm)", "Min": int(np.min(red_ch)), "Max": int(np.max(red_ch)), "Mean": round(float(np.mean(red_ch)), 1), "Std": round(float(np.std(red_ch)), 1), "Observation": "Saturated by choroid"},
    {"Channel": "Green Channel (λ ≈ 540-570nm)", "Min": int(np.min(green_ch)), "Max": int(np.max(green_ch)), "Mean": round(float(np.mean(green_ch)), 1), "Std": round(float(np.std(green_ch)), 1), "Observation": "Peak vascular contrast"},
    {"Channel": "Blue Channel (λ < 480nm)", "Min": int(np.min(blue_ch)), "Max": int(np.max(blue_ch)), "Mean": round(float(np.mean(blue_ch)), 1), "Std": round(float(np.std(blue_ch)), 1), "Observation": "Noisy / scattered"}
])
display(df_ch_stats)"""

if old_c14_tail in cell_14_src:
    nb.cells[14]["source"] = cell_14_src.replace(old_c14_tail, new_c14_tail)
    print("[OK] Updated Cell 14 in Notebook 1.")

with open(path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Saved updated {path}")
