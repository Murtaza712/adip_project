"""
DRdiag — Multimodal Graph Neural Network for Diabetic Retinopathy
ManimGX video · All 6 scenes.

Inspect a scene:
    manimgx inspect drdiag_video.py Scene1Intro

Render a single scene (draft):
    manimgx render drdiag_video.py Scene1Intro -r 1280x720 --fps 30 -o out/scene1.mp4

Render all scenes at full quality:
    for s in Scene1Intro Scene2CNN Scene3Node Scene4Graph Scene5Fusion Scene6Critique; do
        manimgx render drdiag_video.py $s -r 1920x1080 --fps 60 -o out/${s}.mp4
    done
"""

import manimgx as m
import os, random, math
import numpy as np

# ---------------------------------------------------------------------------
# Dataset paths
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.normpath(
    os.path.join(_HERE, "..", "..", "02_Paper_Replication_Zedadra2025",
                 "dataset", "aptos2019", "colored_images")
)

STAGE_DIRS = {0: "No_DR", 1: "Mild", 2: "Moderate", 3: "Severe", 4: "Proliferate_DR"}
STAGE_LABELS = {
    0: "Stage 0 — Normal",
    1: "Stage 1 — Mild NPDR",
    2: "Stage 2 — Moderate NPDR",
    3: "Stage 3 — Severe NPDR",
    4: "Stage 4 — Proliferative DR",
}


def fundus_image(stage: int, index: int = 0, height: float = 3.0):
    folder = os.path.join(DATASET_ROOT, STAGE_DIRS[stage])
    files = sorted(f for f in os.listdir(folder) if f.endswith(".png"))
    path = os.path.join(folder, files[index % len(files)])
    img = m.ImageMobject(path)
    img.scale_to_fit_height(height)
    return img


# ---------------------------------------------------------------------------
# Style helpers — clean, minimal, no colored boxes around text
# ---------------------------------------------------------------------------
def title_text(t, font_size=36):
    return m.Text(t, font_size=font_size, weight=m.BOLD, color=m.WHITE)

def body(t, font_size=22, **kw):
    return m.Text(t, font_size=font_size, color=m.LIGHT_GREY, **kw)

def small(t, font_size=17, **kw):
    return m.Text(t, font_size=font_size, color=m.GREY_B, **kw)

def divider(width=12.0):
    return m.Line(m.LEFT * width / 2, m.RIGHT * width / 2,
                  stroke_width=0.8, color=m.GREY_D)

# Color palette used only on shapes/arrows/bars
BLUE   = "#3B82F6"
GREEN  = "#22C55E"
RED    = "#EF4444"
AMBER  = "#F59E0B"
PURPLE = "#A855F7"
TEAL   = "#14B8A6"


def text_stage(label, sublabel=None, color=m.WHITE):
    """Clean, elegant unboxed text node matching minimal mathematical presentation."""
    t1 = m.Text(label, font_size=17, weight=m.BOLD, color=color)
    if sublabel:
        t2 = m.Text(sublabel, font_size=16, color=m.GREY_B)
        t2.next_to(t1, m.DOWN, buff=0.1)
        return m.VGroup(t1, t2)
    return t1


AKW = dict(stroke_width=2.2, color=m.GREY_B,
           max_tip_length_to_length_ratio=0.08)


# SCENE 1 — Clinical Problem, Dataset & Partitioning
class Scene1Intro(m.Scene):
    def construct(self):
        # Title
        ttl = title_text("DRdiag — Multimodal Graph Neural Network")
        sub = small("Zedadra et al. (2025)  ·  Paper Replication Deep-Dive")
        sub.next_to(ttl, m.DOWN, buff=0.3)
        self.play(m.Write(ttl), run_time=1.4)
        self.play(m.FadeIn(sub, shift=m.UP * 0.2))
        self.wait(1.5)
        self.play(m.FadeOut(ttl), m.FadeOut(sub))

        # Real fundus image
        img = fundus_image(stage=0, index=2, height=3.0)
        img.to_edge(m.LEFT, buff=0.9)
        cap = small("APTOS 2019 — Stage 0  Normal Control")
        cap.next_to(img, m.DOWN, buff=0.2)
        self.play(m.FadeIn(img), m.Write(cap))
        self.wait(0.4)

        # Dataset stats — plain text, no box
        ds_hdr = title_text("Datasets").shift(m.RIGHT * 2.0 + m.UP * 2.1)
        lines = m.VGroup(
            m.Text("Primary:   APTOS 2019  ·  3,662 fundus scans", font_size=20, color=m.LIGHT_GREY),
            m.Text("Secondary: Messidor-2  ·  1,057 verified scans", font_size=20, color=m.LIGHT_GREY),
            m.Text("History:   Synthesized from Figure 2 distributions", font_size=20, color=m.LIGHT_GREY),
        ).arrange(m.DOWN, aligned_edge=m.LEFT, buff=0.3)
        lines.next_to(ds_hdr, m.DOWN, aligned_edge=m.LEFT, buff=0.35)
        lines.to_edge(m.RIGHT, buff=0.5)

        self.play(m.Write(ds_hdr))
        for ln in lines:
            self.play(m.FadeIn(ln, shift=m.RIGHT * 0.1), run_time=0.45)
        self.wait(0.6)

        # Partition bar
        bar_lbl = body("Stratified Split  (Section IV-B)").shift(m.RIGHT * 2.5 + m.DOWN * 0.7)
        self.play(m.Write(bar_lbl))

        splits = [(0.70, BLUE, "Train 70%\n2,562"),
                  (0.10, GREEN,"Val\n10%"),
                  (0.20, AMBER,"Test 20%\n733")]
        total_w = 6.5
        bars, lbls = m.VGroup(), m.VGroup()
        x = -total_w / 2 + 2.5
        for prop, color, txt in splits:
            w = prop * total_w
            r = m.Rectangle(width=w, height=0.55,
                             fill_color=color, fill_opacity=0.85, stroke_width=0)
            r.move_to(m.RIGHT * (x + w / 2) + m.DOWN * 1.7)
            lbl = m.Text(txt, font_size=15, color=m.WHITE).move_to(r)
            bars.add(r); lbls.add(lbl); x += w

        self.play(*[m.GrowFromEdge(b, m.LEFT) for b in bars], run_time=1.2)
        self.play(*[m.FadeIn(l) for l in lbls])

        note = small("Held-out test: untouched until final evaluation").set_color(AMBER)
        note.next_to(bars, m.DOWN, buff=0.25)
        self.play(m.FadeIn(note))

        synth = small(
            "Duration synthesized from Figure 2 clinical distributions:\n"
            "Normal → μ = 2.5 yrs     DR → μ = 14.0 yrs"
        ).next_to(note, m.DOWN, buff=0.3)
        self.play(m.Write(synth))
        self.wait(2.5)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 2 — DenseNet121 Feature Caching & nn.Identity()
class Scene2CNN(m.Scene):
    def construct(self):
        ttl = title_text("CNN Feature Caching — DenseNet121")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        # Real fundus scan on the left (matching Scene 1 layout)
        img = fundus_image(stage=2, index=0, height=3.0)
        img.to_edge(m.LEFT, buff=0.8).shift(m.DOWN * 0.2)
        cap = small("APTOS 2019 — Stage 2 (Moderate DR)\n224 × 224 × 3 (150,528 px)")
        cap.next_to(img, m.DOWN, buff=0.2)
        self.play(m.FadeIn(img), m.Write(cap))

        # Pipeline text steps (NO boxes, clean mathematical typography)
        densenet   = text_stage("DenseNet121", "121 conv layers", BLUE)
        gap        = text_stage("Global Avg Pool", "7x7 to 1x1", TEAL)
        classifier = text_stage("ImageNet Head", "1,000 classes", PURPLE)
        identity   = text_stage("nn.Identity()", "Stripped wire", PURPLE)
        cache      = text_stage("Feature Cache", "1,024-D vector", GREEN)

        pipeline = m.VGroup(densenet, gap, classifier, cache).arrange(m.RIGHT, buff=0.6)
        pipeline.next_to(img, m.RIGHT, buff=0.6).shift(m.UP * 0.8)

        entry = m.Arrow(img.get_right() + m.UP * 0.5, densenet.get_left(), **AKW)
        inner = m.VGroup(*[
            m.Arrow(pipeline[i].get_right(), pipeline[i+1].get_left(), **AKW)
            for i in range(3)
        ])

        self.play(m.GrowArrow(entry))
        for blk, arr in zip([densenet, gap, classifier], inner):
            self.play(m.FadeIn(blk, shift=m.RIGHT * 0.1),
                      m.GrowArrow(arr), run_time=0.55)
        self.play(m.FadeIn(cache, shift=m.RIGHT * 0.1))
        self.wait(0.4)

        # Tensor collapse note — below pipeline
        tn = small("Tensor:  1,024 ch × 7×7  →  collapses to 1,024 features", font_size=16)
        tn.next_to(pipeline, m.DOWN, buff=0.5)
        self.play(m.Write(tn))

        # Morph classifier into nn.Identity pass-through wire
        identity.move_to(classifier)
        self.play(m.ReplacementTransform(classifier, identity), run_time=1.0)
        self.wait(0.5)

        dv = divider().to_edge(m.DOWN, buff=1.4)
        self.play(m.Create(dv))

        result = body("Standalone CNN Baseline  →  92.0% Accuracy  |  κ = 0.839",
                      font_size=19)
        result.next_to(dv, m.DOWN, buff=0.25)
        self.play(m.Write(result))

        limit = small(
            "CNN evaluates every scan in isolation — camera glare causes false positives",
            font_size=15
        ).set_color(AMBER)
        limit.next_to(result, m.DOWN, buff=0.2)
        self.play(m.FadeIn(limit))
        self.wait(2.5)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 3 — The 1,025-D Multimodal Patient Node
class Scene3Node(m.Scene):
    def construct(self):
        ttl = title_text("The Multimodal Patient Node  —  ℝ¹⁰²⁵")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        # Real patient fundus scan on the left (matching Scene 1 standard)
        img = fundus_image(stage=1, index=3, height=3.0)
        img.to_edge(m.LEFT, buff=0.8).shift(m.DOWN * 0.2)
        cap = small("Patient Retina Scan\n(Mild NPDR with Glare)", font_size=15).set_color(AMBER)
        cap.next_to(img, m.DOWN, buff=0.2)
        self.play(m.FadeIn(img), m.Write(cap))

        # Node breakdown on the right
        node_title = m.Text("Single Patient Vector Representation", font_size=17, weight=m.BOLD, color=m.WHITE)
        node_title.shift(m.RIGHT * 2.2 + m.UP * 1.8)

        # Cassette — two bracketed parts (pure clean text/labels)
        vis_title = m.Text("1,024 Visual Features", font_size=16, weight=m.BOLD, color=BLUE)
        vis_sub   = m.Text("Extracted via DenseNet121 GAP [ +2.84, -0.15, ..., +0.73 ]", font_size=13, color=m.GREY_B).next_to(vis_title, m.DOWN, buff=0.08, aligned_edge=m.LEFT)
        vis_part  = m.VGroup(vis_title, vis_sub)

        dur_title = m.Text("1 Patient History Scalar", font_size=16, weight=m.BOLD, color=AMBER)
        dur_sub   = m.Text("Disease duration: 14.5 years (Synthesized from Fig. 2)", font_size=13, color=m.GREY_B).next_to(dur_title, m.DOWN, buff=0.08, aligned_edge=m.LEFT)
        dur_part  = m.VGroup(dur_title, dur_sub)

        cassette = m.VGroup(vis_part, dur_part).arrange(m.DOWN, buff=0.35, aligned_edge=m.LEFT)
        cassette.next_to(node_title, m.DOWN, buff=0.35, aligned_edge=m.LEFT)

        arrow_from_img = m.Arrow(img.get_right() + m.UP * 0.5, cassette.get_left() + m.UP * 0.5, **AKW)

        self.play(m.Write(node_title))
        self.play(m.GrowArrow(arrow_from_img), m.FadeIn(vis_part, shift=m.RIGHT * 0.1))
        self.play(m.FadeIn(dur_part, shift=m.RIGHT * 0.1))
        self.wait(0.5)

        # Mathematical formulation
        eq = m.MathTex(
            r"\mathbf{x}_{\text{node}} = [\,\mathbf{f}_{\text{cnn}}\,(1,024)\;\parallel\;\text{Duration}\,(1)\,] \in \mathbb{R}^{1025}",
            font_size=24, color=m.WHITE
        ).next_to(cassette, m.DOWN, buff=0.45, aligned_edge=m.LEFT)
        self.play(m.Write(eq))
        self.wait(0.6)

        # Baseline comparison note
        dv = divider().to_edge(m.DOWN, buff=1.4)
        self.play(m.Create(dv))

        result = body("Standalone CNN Baseline  →  92.0% Accuracy (Misclassified due to camera glare)",
                      font_size=18).set_color(AMBER)
        result.next_to(dv, m.DOWN, buff=0.25)
        need = small("Collective graph context is required to correct isolated vision errors",
                     font_size=15).next_to(result, m.DOWN, buff=0.2)

        self.play(m.Write(result))
        self.play(m.FadeIn(need))
        self.wait(2.5)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 4 — Patient Similarity Graph (k-NN Manifold)
class Scene4Graph(m.Scene):
    def construct(self):
        ttl = title_text("Patient Similarity Graph  —  k = 5 Nearest Neighbors", font_size=31)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        # Equations in top-right
        cos_eq = m.MathTex(
            r"S_{ij} = \frac{\mathbf{x}_i \cdot \mathbf{x}_j}{\|\mathbf{x}_i\|_2\,\|\mathbf{x}_j\|_2}",
            font_size=23, color=m.GREY_B,
        ).to_edge(m.RIGHT, buff=0.7).shift(m.UP * 2.05)

        lap_eq = m.MathTex(
            r"\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}",
            font_size=22, color=m.GREY_B,
        ).next_to(cos_eq, m.DOWN, buff=0.25)
        self.play(m.Write(cos_eq), m.Write(lap_eq))

        # Helper to build a connected cluster with node circles + edges + dashed boundary
        def create_patient_cluster(n_nodes, center, radius, color, label_text):
            np.random.seed(42 if "Normal" in label_text else 101)
            # 1. Cluster boundary circle
            boundary = m.DashedVMobject(
                m.Circle(radius=radius + 0.35, color=color, stroke_width=1.5, stroke_opacity=0.6).move_to(center),
                num_dashes=30
            )

            # 2. Nodes positioned inside the cluster
            points = []
            for _ in range(n_nodes):
                r = radius * np.sqrt(np.random.uniform(0.1, 0.95))
                theta = np.random.uniform(0, 2 * np.pi)
                pt = center + np.array([r * np.cos(theta), r * np.sin(theta), 0])
                points.append(pt)

            node_mobs = m.VGroup(*[
                m.Circle(
                    radius=0.1,
                    color=color,
                    fill_color=color,
                    fill_opacity=0.8,
                    stroke_color=m.WHITE,
                    stroke_width=1.0,
                ).move_to(pt)
                for pt in points
            ])

            # 3. Connect each node to its 2-3 closest internal neighbors
            edge_list = []
            for i, p1 in enumerate(points):
                dists = [(j, np.linalg.norm(p1 - p2)) for j, p2 in enumerate(points) if i != j]
                dists.sort(key=lambda x: x[1])
                for j, _ in dists[:2]:
                    if i < j:
                        edge_list.append(
                            m.Line(
                                p1, points[j],
                                stroke_color=color,
                                stroke_width=1.2,
                                stroke_opacity=0.45
                            )
                        )
            edges_group = m.VGroup(*edge_list)

            # 4. Cluster Label (below the boundary, clear of the equations)
            lbl = small(label_text, font_size=17).set_color(color)
            lbl.next_to(boundary, m.DOWN, buff=0.12)

            return boundary, node_mobs, edges_group, lbl, points

        # Build Normal and DR clusters
        norm_b, norm_nodes, norm_edges, norm_lbl, norm_pts = create_patient_cluster(
            12, m.LEFT * 3.8 + m.DOWN * 0.75, 1.2, GREEN, "Normal Cluster (Stage 0)"
        )
        dr_b, dr_nodes, dr_edges, dr_lbl, dr_pts = create_patient_cluster(
            14, m.RIGHT * 2.8 + m.DOWN * 0.75, 1.3, RED, "DR Cluster (Stages 1–4)"
        )

        # Animate clusters appearing with their graph structure
        self.play(
            m.Create(norm_b), m.Write(norm_lbl),
            m.Create(dr_b), m.Write(dr_lbl),
            run_time=1.0
        )
        self.play(
            m.LaggedStart(*[m.GrowFromCenter(n) for n in norm_nodes], lag_ratio=0.04),
            m.Create(norm_edges),
            m.LaggedStart(*[m.GrowFromCenter(n) for n in dr_nodes], lag_ratio=0.04),
            m.Create(dr_edges),
            run_time=1.4
        )
        self.wait(0.4)

        # Ambiguous patient node right in the middle (pure graph node, NO fundus image)
        amb_pt = m.LEFT * 0.5 + m.DOWN * 0.75
        amb_node = m.Circle(
            radius=0.18,
            color=AMBER,
            fill_color=AMBER,
            fill_opacity=1.0,
            stroke_color=m.WHITE,
            stroke_width=2.0
        ).move_to(amb_pt)

        amb_lbl = small("Ambiguous Node\n(Camera Glare)", font_size=15).set_color(AMBER)
        amb_lbl.next_to(amb_node, m.DOWN, buff=0.2)

        self.play(
            m.GrowFromCenter(amb_node),
            m.Write(amb_lbl)
        )
        self.wait(0.5)

        # Find k=5 nearest neighbors in the DR cluster
        dr_dists = [(i, np.linalg.norm(amb_pt - pt)) for i, pt in enumerate(dr_pts)]
        dr_dists.sort(key=lambda x: x[1])
        k5_indices = [idx for idx, _ in dr_dists[:5]]

        # Animated k=5 nearest neighbor edges linking test patient to clinical matches
        k5_edges = m.VGroup(*[
            m.DashedLine(
                amb_node.get_center(), dr_nodes[idx].get_center(),
                stroke_width=2.2, color=AMBER, dash_length=0.1
            )
            for idx in k5_indices
        ])

        k_lbl = small("k=5 Nearest Clinical Neighbors (Cosine Similarity)", font_size=16).set_color(AMBER)
        k_lbl.to_edge(m.DOWN, buff=0.8)

        self.play(
            m.LaggedStart(*[m.Create(e) for e in k5_edges], lag_ratio=0.15),
            m.Write(k_lbl),
            run_time=1.2
        )
        self.wait(0.5)

        # Highlight the 5 neighbor nodes
        highlight_rings = m.VGroup(*[
            m.Circle(radius=0.22, color=AMBER, stroke_width=2.5).move_to(dr_nodes[idx])
            for idx in k5_indices
        ])
        self.play(m.LaggedStart(*[m.Create(r) for r in highlight_rings], lag_ratio=0.1), run_time=0.6)

        # Fade out the label before moving into the dense cluster to prevent clutter
        self.play(m.FadeOut(amb_lbl), run_time=0.4)

        # The 5 neighbors pull the test patient into the DR cluster
        target_pt = m.RIGHT * 1.5 + m.DOWN * 0.75
        pull_note = small(
            "Graph Consensus: Collective clinical evidence pulls patient into DR diagnosis!",
            font_size=16
        ).set_color(GREEN).to_edge(m.DOWN, buff=0.4)

        # Dynamic update of edges as node moves
        self.play(
            amb_node.animate.move_to(target_pt),
            *[
                k5_edges[k_i].animate.put_start_and_end_on(target_pt, dr_nodes[idx].get_center())
                for k_i, idx in enumerate(k5_indices)
            ],
            m.FadeTransform(k_lbl, pull_note),
            run_time=1.6
        )
        self.wait(2.5)

        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 5 — 2-Layer GCN & Adaptive Fusion Gate
class Scene5Fusion(m.Scene):
    def construct(self):
        ttl = title_text("2-Layer GCN  +  Adaptive Fusion Gate")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        # Real input fundus image on the left (matching Scene 1 standard)
        img = fundus_image(stage=0, index=4, height=2.4)
        img.to_edge(m.LEFT, buff=0.65).shift(m.DOWN * 0.4)
        cap = small("Input Patient Retina\n(224 × 224 × 3)", font_size=15)
        cap.next_to(img, m.DOWN, buff=0.2)
        self.play(m.FadeIn(img), m.Write(cap))

        # Stream 1 — CNN (pure text, NO enclosing box)
        cnn_title = m.Text("Stream 1: DenseNet121 Backbone", font_size=17, weight=m.BOLD, color=BLUE)
        cnn_sub   = m.Text("Visual features in isolation", font_size=15, color=m.GREY_B).next_to(cnn_title, m.DOWN, buff=0.08, aligned_edge=m.LEFT)
        cnn = m.VGroup(cnn_title, cnn_sub).next_to(img, m.RIGHT, buff=0.9).shift(m.UP * 1.5)
        cnn_score = small("s_cnn = 92.0%", font_size=16).next_to(cnn, m.RIGHT, buff=0.35)

        # Stream 2 — GCN (pure text, NO enclosing box)
        gcn_title = m.Text("Stream 2: 2-Layer GCN", font_size=17, weight=m.BOLD, color=PURPLE)
        gcn_sub   = m.Text("Propagates collective patient graph consensus", font_size=15, color=m.GREY_B).next_to(gcn_title, m.DOWN, buff=0.08, aligned_edge=m.LEFT)
        gcn = m.VGroup(gcn_title, gcn_sub).next_to(img, m.RIGHT, buff=0.9).shift(m.DOWN * 1.1)
        gcn_score = small("s_gnn = 97.54%", font_size=16).set_color(GREEN).next_to(gcn, m.RIGHT, buff=0.35)

        a1 = m.Arrow(img.get_right() + m.UP * 0.75, cnn.get_left(), **AKW)
        a2 = m.Arrow(img.get_right() + m.DOWN * 0.35, gcn.get_left(), **AKW)
        self.play(m.FadeIn(cnn), m.FadeIn(gcn), m.GrowArrow(a1), m.GrowArrow(a2))
        self.play(m.Write(cnn_score), m.Write(gcn_score))
        self.wait(0.4)

        # Fusion gate — vertically centred in the right column
        gate_eq = m.MathTex(
            r"\mathbf{s}_{\text{final}} = (1 - \alpha)\,\mathbf{s}_{\text{cnn}}"
            r" + \alpha\,\mathbf{s}_{\text{gnn}}",
            font_size=19, color=m.WHITE,
        ).move_to(m.RIGHT * 4.35 + m.UP * 0.15)

        alpha_note = small("α = σ(θ_α) learnable gate", font_size=15).set_color(m.GREY_B)
        alpha_note.next_to(gate_eq, m.UP, buff=0.22)

        a3 = m.Arrow(cnn_score.get_right() + m.RIGHT * 0.1,
                     gate_eq.get_left() + m.UP * 0.35, **AKW)
        a4 = m.Arrow(gcn_score.get_right() + m.RIGHT * 0.1,
                     gate_eq.get_left() + m.DOWN * 0.35, **AKW)
        self.play(m.Write(gate_eq), m.GrowArrow(a3), m.GrowArrow(a4))
        self.play(m.Write(alpha_note))
        self.wait(0.4)

        # Alpha slider — beneath the fusion equation, clear of the incoming arrows
        track = m.Line(m.LEFT * 0.7, m.RIGHT * 0.7, stroke_width=2, color=m.GREY_D)
        track.next_to(gate_eq, m.DOWN, buff=0.6).shift(m.RIGHT * 0.85)
        knob = m.Dot(track.get_center(), color=AMBER, radius=0.1)
        l_lbl = small("CNN", font_size=16).next_to(track, m.LEFT, buff=0.12).set_color(BLUE)
        r_lbl = small("GCN", font_size=16).next_to(track, m.RIGHT, buff=0.12).set_color(PURPLE)

        self.play(m.Create(track), m.FadeIn(knob), m.Write(l_lbl), m.Write(r_lbl))
        self.play(knob.animate.move_to(track.get_right() + m.LEFT * 0.1), run_time=1.0)
        self.wait(0.4)

        # Transition to clean results view
        self.play(
            m.FadeOut(img), m.FadeOut(cap),
            m.FadeOut(cnn), m.FadeOut(gcn),
            m.FadeOut(cnn_score), m.FadeOut(gcn_score),
            m.FadeOut(a1), m.FadeOut(a2), m.FadeOut(a3), m.FadeOut(a4),
            m.FadeOut(gate_eq), m.FadeOut(alpha_note),
            m.FadeOut(track), m.FadeOut(knob), m.FadeOut(l_lbl), m.FadeOut(r_lbl)
        )

        # Standalone comparison leaderboard — fixed columns, aligned table
        board_title = title_text("Replication Results (733 Unseen Scans)")
        board_title.shift(m.UP * 2.0)

        table_rows = [
            ("CNN Standalone (DenseNet121)", "92.0%", "0.839", m.WHITE),
            ("DRdiag 2-Layer GCN (Graph Alone)", "97.54%", "0.951", GREEN),
            ("DRdiag Adaptive Fusion (α)", "96.6–97.5%", "0.932–0.951", GREEN),
            ("Zedadra et al. Target (Table 4)", "98.0%", "0.960", AMBER),
        ]

        col_x = [-5.4, 0.9, 3.9]
        header_y = 1.05
        row_ys = [0.5, -0.1, -0.7, -1.3]

        def cell(text, x, y, color, size=17, bold=False):
            return m.Text(text, font_size=size, color=color,
                          weight=m.BOLD if bold else m.NORMAL
                          ).move_to(m.RIGHT * x + m.UP * y, aligned_edge=m.LEFT)

        header = m.VGroup(
            cell("Method", col_x[0], header_y, m.GREY_B, bold=True),
            cell("Accuracy", col_x[1], header_y, m.GREY_B, bold=True),
            cell("Kappa", col_x[2], header_y, m.GREY_B, bold=True),
        )
        rule = m.Line(m.LEFT * 6.4, m.RIGHT * 6.4,
                      stroke_width=0.8, color=m.GREY_D).shift(m.UP * 0.75)

        row_group = m.VGroup()
        for (method, acc, kappa, col), y in zip(table_rows, row_ys):
            row_group.add(m.VGroup(
                cell(method, col_x[0], y, col),
                cell(acc, col_x[1], y, col),
                cell(kappa, col_x[2], y, col),
            ))

        self.play(m.Write(board_title), m.Write(header), m.Create(rule))
        for row in row_group:
            self.play(m.FadeIn(row, shift=m.RIGHT * 0.1), run_time=0.4)
        self.wait(3.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 6 — Research Critique & The Binary Illusion
class Scene6Critique(m.Scene):
    def construct(self):
        ttl = title_text("Critical Pitfalls of Zedadra et al. (2025)")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        # Critique 1
        c1 = m.Text("1.  Zero Classical Image Processing",
                     font_size=27, weight=m.BOLD, color=m.WHITE)
        c1.shift(m.UP * 2.0 + m.LEFT * 1.5)
        c1_body = body(
            "No spatial filtering, no Frangi vessel extraction,\n"
            "no skeletonization, no fractal biomarkers.\n"
            "Pure black-box deep learning end-to-end."
        ).next_to(c1, m.DOWN, aligned_edge=m.LEFT, buff=0.2)
        self.play(m.Write(c1))
        self.play(m.FadeIn(c1_body, shift=m.UP * 0.1))
        self.wait(0.8)

        # Critique 2
        dv = divider(width=6.0).next_to(c1_body, m.DOWN, buff=0.45,
                                        aligned_edge=m.LEFT)
        self.play(m.Create(dv))

        c2 = m.Text("2.  The Binary Illusion — 98% is not what it seems",
                     font_size=24, weight=m.BOLD, color=AMBER)
        c2.next_to(dv, m.DOWN, buff=0.35).to_edge(m.LEFT, buff=1.0)
        self.play(m.Write(c2))

        bar_grp = m.VGroup(
            m.Rectangle(width=4.5, height=0.5, fill_color=GREEN, fill_opacity=0.85, stroke_width=0),
            m.Rectangle(width=1.5, height=0.5, fill_color=RED,   fill_opacity=0.85, stroke_width=0),
        ).arrange(m.RIGHT, buff=0).next_to(c2, m.DOWN, buff=0.3, aligned_edge=m.LEFT)

        bar_note = small("Normal (Stage 0)  vs.  Any DR (Stages 1–4)   →   98.0% Accuracy", font_size=15).set_color(m.GREY_B)
        bar_note.next_to(bar_grp, m.DOWN, buff=0.2, aligned_edge=m.LEFT)

        self.play(m.GrowFromEdge(bar_grp[0], m.LEFT),
                  m.GrowFromEdge(bar_grp[1], m.RIGHT), run_time=0.8)
        self.play(m.Write(bar_note))
        self.wait(0.6)

        gap_txt = small("Real clinical need: 5-stage fine-grained classification",
                        font_size=15).set_color(AMBER)
        gap_txt.next_to(bar_note, m.DOWN, buff=0.5, aligned_edge=m.LEFT)
        self.play(m.Write(gap_txt))
        self.wait(1.0)

        # Transition to 5-stage reality
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])

        ttl2 = title_text("5-Stage Reality vs. Binary Shortcut")
        ttl2.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl2))

        stage_colors = [GREEN, "#84CC16", AMBER, "#F97316", RED]
        thumbs = m.VGroup()
        for i in range(5):
            img = fundus_image(stage=i, index=5, height=1.9)
            lbl = small(STAGE_LABELS[i]).set_color(stage_colors[i]).scale(0.8)
            thumbs.add(m.VGroup(img, lbl).arrange(m.DOWN, buff=0.2))

        thumbs.arrange(m.RIGHT, buff=0.3).shift(m.DOWN * 0.1)
        for thumb in thumbs:
            self.play(m.FadeIn(thumb, shift=m.UP * 0.2), run_time=0.45)
        self.wait(0.6)

        result = body("5-Stage Exact Match:  ~28%     Adjacent ±1:  ~60%").set_color(AMBER)
        result.to_edge(m.DOWN, buff=0.9)
        self.play(m.Write(result))

        moe_note = small(
            "This gap motivates our novel contribution: Graph-Gated Mixture of Experts"
        ).set_color(m.GREY_B)
        moe_note.next_to(result, m.DOWN, buff=0.3)
        self.play(m.Write(moe_note))
        self.wait(3.5)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])
