"""
Region-Panel: Part 2 of the Term-2 video (Scenes 7-11, 13)
==========================================================
Novel contribution block: ETDRS 9-sector max-pool MIL ("Region-Panel").
Style matches Part 1 (drdiag_video.py): dark background, amber = paper's
work, GREEN = our novel contribution. No white panels, no fake claims.

Inspect a scene:
    manimgx inspect region_panel_presentation.py Scene7Contribution

Render a scene:
    manimgx render region_panel_presentation.py Scene7Contribution \
        -r 1920x1080 --fps 60 --preset fast --crf 20 -o renders/part2/Scene7Contribution.mp4

Scene list:
    Scene7Contribution  : what is novel about Region-Panel (4 points)
    Scene8ETDRS         : hero fundus -> annotated ETDRS grid overlay (3 steps)
    Scene9Crops         : the 9 real sector crops of the hero -> frozen backbone
    Scene10MIL          : max-pool MIL idea + pooling ablation table
    Scene11Results      : honest results table (95.23% / kappa 0.9045 green)
    Scene13Conclusion   : takeaways + honest negative results
"""

import manimgx as m
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(_HERE, "assets", "region_panel")

HERO_FUNDUS = os.path.normpath(os.path.join(
    _HERE, "..", "02_Paper_Replication_Zedadra2025", "dataset",
    "aptos2019", "colored_images", "No_DR", "00cc2b75cddd.png"))


def asset(name):
    return os.path.join(ASSETS, name)


# ---------------------------------------------------------------------------
# Style helpers: same signature/behaviour as drdiag_video.py
# ---------------------------------------------------------------------------
def title_text(t, font_size=36):
    return m.Text(t, font_size=font_size, weight=m.BOLD, color=m.WHITE)

def body(t, font_size=22, **kw):
    return m.Text(t, font_size=font_size, color=m.LIGHT_GREY, **kw)

def small(t, font_size=17, **kw):
    color = kw.pop("color", m.GREY_B)
    return m.Text(t, font_size=font_size, color=color, **kw)


# Color palette
AMBER = "#F59E0B"   # paper's work (Zedadra)
GREEN = "#22C55E"   # our contribution
BLUE  = "#3B82F6"
RED   = "#EF4444"
PURPLE = "#A855F7"
GREY  = "#9CA3AF"

SECTOR_NAMES = ["central", "inner_N", "inner_E", "inner_S", "inner_W",
                "outer_N", "outer_E", "outer_S", "outer_W"]
SECTOR_SHORT = ["C", "N", "E", "S", "W", "N", "E", "S", "W"]
SECTOR_RING = ["", "inner", "inner", "inner", "inner",
               "outer", "outer", "outer", "outer"]


# ===========================================================================
# SCENE 7: Novel Contribution: Region-Panel
# ===========================================================================
class Scene7Contribution(m.Scene):
    def construct(self):
        ttl = title_text("Novel Contribution: Region-Panel", font_size=32)
        ttl.to_edge(m.UP, buff=0.35)
        sub = small("classical decomposition + learned features + MIL pooling",
                    font_size=17, color=GREEN)
        sub.next_to(ttl, m.DOWN, buff=0.18)
        self.play(m.Write(ttl), m.FadeIn(sub))

        points = [
            ("Classical spatial decomposition",
             "ETDRS 9-sector grid, drawn with classical CV (no learned segmentation)"),
            ("Frozen DenseNet121 backbone",
             "nine 224×224 sector crops per image, backbone weights never updated"),
            ("Max-pool MIL aggregation",
             "image-level prediction = the single most lesion-like sector"),
            ("Fully inductive",
             "no patient graph, no metadata: one unseen scan is enough"),
        ]
        grp = m.VGroup()
        for i, (head, body_txt) in enumerate(points, start=1):
            t = m.Text(head, font_size=23, weight=m.BOLD, color=m.WHITE)
            b = small(body_txt, font_size=15)
            tg = m.VGroup(t, b).arrange(m.DOWN, buff=0.08, aligned_edge=m.LEFT)
            num = m.Text(f"{i}.", font_size=24, weight=m.BOLD, color=GREEN)
            num.next_to(tg, m.LEFT, buff=0.2).align_to(t, m.UP)
            grp.add(m.VGroup(num, tg))
        grp.arrange(m.DOWN, buff=0.5, aligned_edge=m.LEFT).shift(m.UP * 0.25)
        for g in grp:
            self.play(m.FadeIn(g, shift=m.RIGHT * 0.1), run_time=0.55)

        self.wait(0.8)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# ===========================================================================
# SCENE 8: ETDRS Region Extraction
# ===========================================================================
class Scene8ETDRS(m.Scene):
    def construct(self):
        ttl = title_text("ETDRS Region Extraction", font_size=32)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        fundus = m.ImageMobject(HERO_FUNDUS)
        fundus.scale_to_fit_height(3.9).move_to(m.LEFT * 4.3 + m.UP * 0.75)
        overlay = m.ImageMobject(asset("hero_etdrs_grid.png"))
        overlay.scale_to_fit_height(4.3).move_to(m.RIGHT * 3.3 + m.UP * 0.75)

        self.play(m.FadeIn(fundus))
        arrow = m.Arrow(fundus.get_right() + m.RIGHT * 0.08, overlay.get_left() + m.LEFT * 0.08,
                        color=m.WHITE, stroke_width=2.5, buff=0.0)
        cap = small("actual pipeline output", font_size=14)
        cap.next_to(arrow, m.UP, buff=0.15)
        self.play(m.GrowArrow(arrow), m.FadeIn(cap), m.FadeIn(overlay))

        steps = [
            ("1.", "Segment the field of view (amber circle)", AMBER),
            ("2.", "Locate the macular dark blotch → fovea", m.WHITE),
            ("3.", "Rings at 0.22 / 0.55 / 0.95 × FOV radius → 9 sectors", GREEN),
        ]
        grp = m.VGroup()
        for num, txt, col in steps:
            n = m.Text(num, font_size=17, weight=m.BOLD, color=col)
            t = small(txt, font_size=16, color=m.LIGHT_GREY)
            n.next_to(t, m.LEFT, buff=0.2).align_to(t, m.UP)
            grp.add(m.VGroup(n, t))
        grp.arrange(m.DOWN, buff=0.25, aligned_edge=m.LEFT).to_edge(m.DOWN, buff=0.45)
        for g in grp:
            self.play(m.FadeIn(g, shift=m.UP * 0.1), run_time=0.4)

        self.wait(1.2)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# ===========================================================================
# SCENE 9: 9 Sector Crops -> Frozen Backbone
# ===========================================================================
class Scene9Crops(m.Scene):
    def construct(self):
        ttl = title_text("9 Sector Crops → Frozen Backbone", font_size=32)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        cells = m.VGroup()
        for i in range(9):
            img = m.ImageMobject(asset(f"hero_sector_{i:02d}.png"))
            img.scale_to_fit_height(1.55)
            ring = SECTOR_RING[i]
            name = SECTOR_NAMES[i] if ring == "" else f"{ring} {SECTOR_SHORT[i]}"
            lbl = small(name, font_size=18,
                        color=GREEN if ring == "" else m.GREY_B)
            cells.add(m.VGroup(img, lbl).arrange(m.DOWN, buff=0.1))
        grid = m.VGroup(*[cells[i * 3:(i + 1) * 3] for i in range(3)])
        for r, row_cells in enumerate(grid):
            row_cells.arrange(m.RIGHT, buff=0.22)
        grid.arrange(m.DOWN, buff=0.25).scale(0.92)
        grid.move_to(m.LEFT * 3.0 + m.DOWN * 0.1)
        self.play(m.LaggedStart(*[m.FadeIn(c, shift=m.UP * 0.15) for c in cells],
                                lag_ratio=0.07))

        right = m.VGroup(
            m.Text("One shared backbone, frozen", font_size=21, weight=m.BOLD, color=GREEN),
            small("9 crops  →  9 feature vectors per image", font_size=17, color=m.LIGHT_GREY),
            small("backbone weights never updated", font_size=17, color=m.LIGHT_GREY),
            small("(same architecture as the paper's CNN branch: DenseNet121)", font_size=14),
        ).arrange(m.DOWN, buff=0.32, aligned_edge=m.LEFT)
        right.next_to(grid, m.RIGHT, buff=1.1).shift(m.UP * 0.3)
        self.play(m.LaggedStart(*[m.FadeIn(t) for t in right], lag_ratio=0.2))

        self.wait(1.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# ===========================================================================
# SCENE 10: Max-Pool MIL
# ===========================================================================
class Scene10MIL(m.Scene):
    def construct(self):
        ttl = title_text("Max-Pool MIL", font_size=32)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        # Pipeline: 9 vectors → head → 9 logits → MAX → image prediction
        box_w, box_h = 2.1, 0.85
        p1 = m.VGroup(
            m.Rectangle(width=box_w, height=box_h, stroke_color=GREEN, stroke_width=1.5,
                        fill_color=GREEN, fill_opacity=0.10),
            m.Text("9 sector feature\nvectors", font_size=15, color=m.WHITE),
        )
        p1[1].move_to(p1[0])
        p2 = m.VGroup(
            m.Rectangle(width=box_w, height=box_h, stroke_color=BLUE, stroke_width=1.5,
                        fill_color=BLUE, fill_opacity=0.10),
            m.Text("shared head\n(one, not nine)", font_size=15, color=m.WHITE),
        )
        p2[1].move_to(p2[0])
        p3 = m.VGroup(
            m.Rectangle(width=box_w, height=box_h, stroke_color=m.GREY_B, stroke_width=1.2),
            m.Text("9 logits", font_size=15, color=m.WHITE),
        )
        p3[1].move_to(p3[0])
        p4 = m.Text("MAX", font_size=26, weight=m.BOLD, color=GREEN)
        p5 = m.Text("image prediction", font_size=19, weight=m.BOLD, color=m.WHITE)

        row = m.VGroup(p1, p2, p3, p4, p5).arrange(m.RIGHT, buff=0.5)
        row.shift(m.UP * 2.0)
        arrows = m.VGroup(*[m.Arrow(row[i].get_right(), row[i + 1].get_left(),
                                    color=m.GREY_B, stroke_width=2, buff=0.06,
                                    max_stroke_width_to_length_ratio=10)
                            for i in range(4)])
        self.play(m.LaggedStart(*[m.FadeIn(p, shift=m.UP * 0.15) for p in row], lag_ratio=0.18))
        self.play(m.LaggedStart(*[m.GrowArrow(a) for a in arrows], lag_ratio=0.12))

        why1 = body("A sector is an instance: one lesion-bearing sector", font_size=17)
        why2 = body("is enough to flip the image; any of the 9 regions can drive the prediction.", font_size=17)
        why = m.VGroup(why1, why2).arrange(m.DOWN, buff=0.15, aligned_edge=m.LEFT)
        why.move_to(m.UP * 0.35)
        why.align_to(ttl, m.LEFT).shift(m.RIGHT * 0.6)
        self.play(m.FadeIn(why))

        # Ablation table
        hdr = m.VGroup(
            m.Text("Pooling strategy (ablation)", font_size=17, weight=m.BOLD, color=m.GREY_B),
            m.Text("Acc", font_size=17, weight=m.BOLD, color=m.GREY_B),
            m.Text("Kappa", font_size=17, weight=m.BOLD, color=m.GREY_B),
        )
        hdr_x = [m.LEFT * 3.4, m.RIGHT * 2.6, m.RIGHT * 0.9]
        HDR_Y = m.DOWN * 1.35
        hdr_grp = m.VGroup(*[
            hdr[i].move_to(HDR_Y + hdr_x[i], aligned_edge=m.LEFT if i == 0 else m.RIGHT)
            for i in range(3)])
        rule = m.Line(m.LEFT * 3.6, m.RIGHT * 1.2, stroke_width=1.0,
                      color=m.GREY_D).shift(m.DOWN * 1.55)

        rows_data = [
            ("Max-pool  (ours, novel)",  "95.23%", "0.9045", GREEN),
            ("Attention-gated MIL",      "94.54%", "0.8908", m.WHITE),
            ("Mean-pool",                "93.18%", "0.8635", m.WHITE),
        ]
        rows = m.VGroup()
        for (name, acc, kap, col) in rows_data:
            r = m.VGroup(
                m.Text(name, font_size=17,
                       color=col, weight=m.BOLD if col == GREEN else m.NORMAL),
                m.Text(acc, font_size=17, color=col),
                m.Text(kap, font_size=17, color=col),
            )
            for i in range(3):
                r[i].move_to(m.DOWN * (1.92 + 0.52 * len(rows)) + hdr_x[i],
                             aligned_edge=m.LEFT if i == 0 else m.RIGHT)
            rows.add(r)
        self.play(m.Write(hdr_grp), m.Create(rule),
                  m.LaggedStart(*[m.FadeIn(r, shift=m.RIGHT * 0.1) for r in rows], lag_ratio=0.15))

        self.wait(1.2)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# ===========================================================================
# SCENE 11: Results
# ===========================================================================
class Scene11Results(m.Scene):
    def construct(self):
        ttl = title_text("Results: 95.23% on unseen data", font_size=30)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        hdr = m.VGroup(
            m.Text("Model", font_size=17, weight=m.BOLD, color=m.GREY_B),
            m.Text("Acc", font_size=17, weight=m.BOLD, color=m.GREY_B),
            m.Text("Kappa", font_size=17, weight=m.BOLD, color=m.GREY_B),
        )
        rows_data = [
            ("Max-pool MIL (ours)",              "95.23%", "0.9045", GREEN),
            ("Attention-MIL, gated (ours)",      "94.54%", "0.8908", m.WHITE),
            ("Mean-pool MIL (ours)",             "93.18%", "0.8635", m.WHITE),
            ("Standalone DenseNet121 (ours)",    "95.91%", "0.9181", m.WHITE),
            ("DRdiag fusion, replicated (ours)", "96.59%", "0.932",  m.WHITE),
            ("Paper Table 4 (transductive)",     "98.00%", "0.960",  AMBER),
        ]
        col_x = [m.LEFT * 6.2, m.RIGHT * 2.9, m.RIGHT * 1.0]

        hdr_y = m.UP * 1.9
        hdr_grp = m.VGroup(*[hdr[i].move_to(col_x[i] + hdr_y, aligned_edge=m.LEFT if i == 0 else m.RIGHT)
                             for i in range(3)])
        rule = m.Line(m.LEFT * 6.5, m.RIGHT * 1.3, stroke_width=1.0, color=m.GREY_D).shift(hdr_y + m.DOWN * 0.18)

        self.play(m.Write(hdr_grp), m.Create(rule))

        row_grp = m.VGroup()
        y = 1.25
        for (name, acc, kap, col) in rows_data:
            row_grp.add(m.VGroup(
                m.Text(name, font_size=17, color=col, weight=m.BOLD if col == GREEN else m.NORMAL)
                    .move_to(col_x[0] + m.DOWN * y, aligned_edge=m.LEFT),
                m.Text(acc, font_size=17, color=col).move_to(col_x[1] + m.DOWN * y, aligned_edge=m.RIGHT),
                m.Text(kap, font_size=17, color=col).move_to(col_x[2] + m.DOWN * y, aligned_edge=m.RIGHT),
            ))
            y -= 0.55
        self.play(m.LaggedStart(*[m.FadeIn(r, shift=m.RIGHT * 0.1) for r in row_grp], lag_ratio=0.15))

        self.wait(2.5)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])





# ===========================================================================
# SCENE 13: Takeaways & Honest Limitations
# ===========================================================================
class Scene13Conclusion(m.Scene):
    def construct(self):
        ttl = title_text("Takeaways: Including the Failures", font_size=32)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        lines = [
            ("Works:",     "Region-Panel reaches 95.23% / κ 0.9045: fully inductive, no metadata",
             GREEN, True),
            ("Context:",   "98% (paper) is transductive; 95.23% is the strongest inductive result we know of",
             AMBER, False),
            ("Negative:",  "DINOv3 backbone → 93.18% (worse); TTA & ensembling → no change", RED, False),
            ("Trade-off:", "ETDRS crops drop the far periphery, costs ≈0.7 pts vs the full-image CNN",
             m.GREY_B, False),
        ]
        grp = m.VGroup()
        for head, txt, col, bold in lines:
            h = m.Text(head, font_size=21, weight=m.BOLD, color=col)
            t = m.Text(txt, font_size=20, color=col, weight=m.BOLD if bold else m.NORMAL)
            grp.add(m.VGroup(h, t).arrange(m.RIGHT, buff=0.3, aligned_edge=m.UP))
        grp.arrange(m.DOWN, buff=0.5, aligned_edge=m.LEFT).shift(m.UP * 0.55)
        for g in grp:
            self.play(m.FadeIn(g, shift=m.RIGHT * 0.1), run_time=0.5)

        final = m.Text("Simple anatomy-aware decomposition + max-pool MIL: competitive without graphs, "
                       "explainable per sector.", font_size=17, weight=m.BOLD, color=m.WHITE)
        final.to_edge(m.DOWN, buff=0.7)
        self.play(m.Write(final))

        self.wait(2.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])
