"""
Region-Panel — Divide-and-Rule Fundus Classification
====================================================
ManimGX visualization of the novel contribution pipeline:
  1. Load a real fundus scan (APTOS-style)
  2. Isolate the green channel & field-of-view mask
  3. Localize the macular dark blotch (fovea) + inscribe the ETDRS 9-sector grid
  4. Extract the 9 sector crops
  5. Run 9 per-sector classifiers (a..i) + attention-gated fusion
  6. Report metrics vs the replication baselines

Render:
  manimgx render region_panel_video.py Scene1Title -r 1920x1080 --fps 60 -o out.mp4
  (or run render_region_panel.sh)
"""

import manimgx as m
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(_HERE, "assets", "region_panel")

def asset(name):
    return os.path.join(ASSETS, name)

def title_text(t, font_size=36):
    return m.Text(t, font_size=font_size, weight=m.BOLD, color=m.WHITE)

def body(t, font_size=22, **kw):
    return m.Text(t, font_size=font_size, color=m.LIGHT_GREY, **kw)

def small(t, font_size=17, **kw):
    color = kw.pop("color", m.GREY_B)
    return m.Text(t, font_size=font_size, color=color, **kw)

GREEN = "#22C55E"
AMBER = "#F59E0B"
BLUE  = "#3B82F6"
PURPLE = "#A855F7"
RED   = "#EF4444"
GREY  = "#9CA3AF"


# SCENE 1 — Title
class Scene1Title(m.Scene):
    def construct(self):
        ttl = title_text("Region-Panel: Divide-and-Rule Fundus Classification")
        sub = small("Novel contribution — ETDRS 9-sector attention-MIL over frozen DenseNet121")
        sub.next_to(ttl, m.DOWN, buff=0.35)
        self.play(m.Write(ttl), run_time=1.4)
        self.play(m.FadeIn(sub, shift=m.UP * 0.2))
        self.wait(2.0)
        self.play(m.FadeOut(ttl), m.FadeOut(sub))


# SCENE 2 — Load a real fundus scan
class Scene2Fundus(m.Scene):
    def construct(self):
        ttl = title_text("Step 1 — A real fundus scan (APTOS 2019)")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        img = m.ImageMobject(asset("01_original.png"))
        img.scale_to_fit_height(4.6)
        img.to_edge(m.LEFT, buff=0.9).shift(m.DOWN * 0.3)
        cap = small("APTOS 2019 fundus photograph\n224 x 224 px (downsampled)").next_to(img, m.DOWN, buff=0.25)
        self.play(m.FadeIn(img), m.Write(cap))
        self.wait(0.6)

        note = body("Disease: Diabetic Retinopathy (DR)\nClinician labels: 5 ICDR stages", font_size=19)
        note.to_edge(m.RIGHT, buff=0.9).shift(m.UP * 0.6)
        self.play(m.Write(note))
        self.wait(2.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 3 — Green channel + FOV mask
class Scene3FOV(m.Scene):
    def construct(self):
        ttl = title_text("Step 2 — Green channel + field-of-view mask")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        img = m.ImageMobject(asset("02_green.png"))
        img.scale_to_fit_height(4.6)
        img.to_edge(m.LEFT, buff=0.9).shift(m.DOWN * 0.3)
        cap = small("Green channel (max hemoglobin contrast)\nFOV mask eroded 5 px").next_to(img, m.DOWN, buff=0.25)
        self.play(m.FadeIn(img), m.Write(cap))

        note = body("Hemoglobin absorbs at ~540 nm,\nso green gives maximal vessel/lesion contrast.", font_size=18)
        note.to_edge(m.RIGHT, buff=0.9).shift(m.UP * 0.6)
        self.play(m.Write(note))
        self.wait(2.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 4 — ETDRS 9-sector grid overlay
class Scene4Grid(m.Scene):
    def construct(self):
        ttl = title_text("Step 3 — FOV-inscribed ETDRS 9-sector grid")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        img = m.ImageMobject(asset("04_etdrs_grid.png"))
        img.scale_to_fit_height(4.6)
        img.to_edge(m.LEFT, buff=0.9).shift(m.DOWN * 0.3)
        cap = small("Central circle + 2 quadrant-divided annuli\nclipped to the FOV").next_to(img, m.DOWN, buff=0.25)
        self.play(m.FadeIn(img), m.Write(cap))

        sectors = m.VGroup(*[
            m.Text(f"{i}: {n}", font_size=18, color=m.GREY_B)
            for i, n in enumerate(["central", "inner_N", "inner_E", "inner_S", "inner_W",
                                    "outer_N", "outer_E", "outer_S", "outer_W"])
        ]).arrange(m.DOWN, aligned_edge=m.LEFT, buff=0.12)
        sectors.to_edge(m.RIGHT, buff=0.9).shift(m.UP * 0.9)
        hdr = small("9 sectors (a..i)", font_size=17, color=m.WHITE).next_to(sectors, m.UP, buff=0.2, aligned_edge=m.LEFT)
        self.play(m.Write(hdr))
        for s in sectors:
            self.play(m.FadeIn(s, shift=m.RIGHT * 0.05), run_time=0.18)
        self.wait(2.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 5 — Sector crops
class Scene5Crops(m.Scene):
    def construct(self):
        ttl = title_text("Step 4 — Extract the 9 sector crops")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        crops = m.ImageMobject(asset("05_sector_crops.png"))
        crops.scale_to_fit_height(4.6)
        crops.to_edge(m.LEFT, buff=0.9).shift(m.DOWN * 0.3)
        cap = small("Each sector: masked, cropped, square-padded,\nresized to 224 x 224").next_to(crops, m.DOWN, buff=0.25)
        self.play(m.FadeIn(crops), m.Write(cap))

        note = body("Each crop is fed to a frozen\nDenseNet121 (ImageNet) backbone\n-> 9 x 1024-D feature vectors", font_size=18)
        note.to_edge(m.RIGHT, buff=0.9).shift(m.UP * 0.6)
        self.play(m.Write(note))
        self.wait(2.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 6 — Per-sector classifiers + fusion
class Scene6Classifiers(m.Scene):
    def construct(self):
        ttl = title_text("Step 5 — 9 per-sector classifiers + fusion")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        sectors_names = ["central", "inner_N", "inner_E", "inner_S", "inner_W",
                         "outer_N", "outer_E", "outer_S", "outer_W"]
        boxes = m.VGroup()
        for n in sectors_names:
            b = m.VGroup(
                m.Rectangle(width=1.5, height=0.7, fill_color=BLUE, fill_opacity=0.15, stroke_color=BLUE, stroke_width=1.5),
                m.Text(n, font_size=13, color=m.WHITE),
            )
            b[1].move_to(b[0])
            boxes.add(b)
        boxes.arrange(m.RIGHT, buff=0.25).scale(0.85).shift(m.UP * 0.6)
        self.play(m.LaggedStart(*[m.FadeIn(b, shift=m.DOWN * 0.1) for b in boxes], lag_ratio=0.08))

        # fusion
        gate = m.Text("Fusion: max / attention / mean", font_size=18, weight=m.BOLD, color=AMBER)
        gate.shift(m.DOWN * 0.6)
        self.play(m.Write(gate))
        arrow = m.Arrow(gate.get_top(), gate.get_top() + m.UP * 0.0, **{"stroke_width": 1.5, "color": m.GREY_B})
        # connect boxes to gate
        conn = m.VGroup(*[m.Line(b.get_bottom(), gate.get_top(), stroke_width=1.0, color=m.GREY_D) for b in boxes])
        self.play(m.Create(conn))
        self.wait(0.5)

        result = m.Text("Output: Normal (0)  vs  Referable DR (1)", font_size=20, weight=m.BOLD, color=GREEN)
        result.next_to(gate, m.DOWN, buff=0.5)
        self.play(m.Write(result))
        self.wait(2.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])


# SCENE 7 — Metrics
class Scene7Metrics(m.Scene):
    def construct(self):
        ttl = title_text("Step 6 — Results (733 APTOS held-out scans)", font_size=32)
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))

        img = m.ImageMobject(asset("06_metrics.png"))
        img.scale_to_fit_width(12.0)
        img.shift(m.DOWN * 0.3)
        self.play(m.FadeIn(img))
        self.wait(3.0)
        self.play(m.FadeOut(img), m.FadeOut(ttl))