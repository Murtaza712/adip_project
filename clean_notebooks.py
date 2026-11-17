import json, re, os

def clean_notebook(path):
    nb = json.load(open(path))
    changed = False
    for cell in nb["cells"]:
        if cell["cell_type"] in ("markdown", "code"):
            src = cell["source"]
            if isinstance(src, str):
                src = [src]
            new_src = []
            for line in src:
                # Remove lines that are just ==== separators (in markdown or code)
                if re.match(r'^\s*={5,}\s*$', line.strip()):
                    changed = True
                    continue
                # Remove print statements that are just ==== separators
                if re.match(r'^\s*print\(f?"={5,}"\)\s*$', line.strip()):
                    changed = True
                    continue
                new_src.append(line)
            cell["source"] = new_src
    # Fix misleading "beats the paper's standalone CNN (91.95%)" text
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            src = "".join(cell["source"])
            if "beats the paper's standalone CNN (91.95%)" in src:
                src = src.replace(
                    "- This beats the paper's standalone CNN (91.95%) by +3.28 points using the same DenseNet121 backbone.\n",
                    "- This outperforms the CNN branch of DRdiag (91.95%, trained jointly with the GNN) by +3.28 points, using the same DenseNet121 backbone.\n"
                )
                cell["source"] = [src]
                changed = True
    if changed:
        json.dump(nb, open(path, "w"), indent=1)
        print(f"Cleaned: {path}")
    else:
        print(f"No changes: {path}")

# Clean active notebooks (not checkpoints)
notebooks = [
    "02_Paper_Replication_Zedadra2025/notebooks/02_densenet121_feature_extractor.ipynb",
    "02_Paper_Replication_Zedadra2025/notebooks/03_drdiag_gnn_and_adaptive_fusion.ipynb",
    "02_Paper_Replication_Zedadra2025/notebooks/04_paper_replication_benchmarks_and_metrics.ipynb",
    "04_Novel_Contribution_RegionPanel/notebooks/03_mil_training_and_evaluation.ipynb",
]

for nb_path in notebooks:
    full = os.path.join("/home/faraz/Projects/adip", nb_path)
    if os.path.exists(full):
        clean_notebook(full)
PY