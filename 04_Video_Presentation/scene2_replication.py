"""
Scene 2: What We Replicated: DRdiag
"""
import manimgx as m
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(_HERE, "assets", "region_panel")

def asset(name):
    return os.path.join(ASSETS, name)

def title_text(t, font_size=36):
    return m.Text(t, font_size=font_size, weight=m.BOLD, color=m.WHITE)

def body(t, font_size=21, **kw):
    return m.Text(t, font_size=font_size, color=m.LIGHT_GREY, **kw)

def small(t, font_size=18, **kw):
    color = kw.pop("color", m.GREY_B)
    return m.Text(t, font_size=font_size, color=color, **kw)

AMBER = "#F59E0B"
GREEN = "#22C55E"
BLUE  = "#3B82F6"
PURPLE = "#A855F7"
GREY  = "#9CA3AF"


class Scene2Replication(m.Scene):
    def construct(self):
        ttl = title_text("What We Replicated: DRdiag (Zedadra et al., IEEE Access 2025)", font_size=28)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        # Left: real fundus image
        fundus = m.ImageMobject(asset("01_original.png"))
        fundus.scale_to_fit_height(3.6)
        fundus.to_edge(m.LEFT, buff=0.8).shift(m.DOWN * 0.3)
        cap = small("Representative fundus photograph").next_to(fundus, m.DOWN, buff=0.25)
        self.play(m.FadeIn(fundus), m.Write(cap))

        # Right: architecture text
        x0 = 2.0
        cnn = m.Text("Stream 1: DenseNet121 (frozen)", font_size=17, weight=m.BOLD, color=BLUE)
        cnn.shift(m.RIGHT * x0 + m.UP * 1.6)
        cnn_sub = small("1024-D features (ImageNet)", font_size=14).next_to(cnn, m.LEFT, buff=0.15)

        gnn = m.Text("Stream 2: Patient k-NN Graph", font_size=17, weight=m.BOLD, color=PURPLE)
        gnn.shift(m.RIGHT * x0 + m.DOWN * 0.2)
        gnn_sub = small("duration → GCN (2-layer)", font_size=14).next_to(gnn, m.LEFT, buff=0.15)

        fusion = m.Text("Adaptive Fusion Gate", font_size=17, weight=m.BOLD, color=AMBER)
        fusion.shift(m.RIGHT * x0 + m.DOWN * 2.0)
        fusion_eq = m.MathTex(r"s_{\text{final}} = (1-\alpha)\,s_{\text{cnn}} + \alpha\,s_{\text{gnn}}", font_size=18, color=m.WHITE)
        fusion_eq.next_to(fusion, m.DOWN, buff=0.15)

        a1 = m.Arrow(cnn.get_bottom(), gnn.get_top(), buff=0.15, **{"stroke_width": 1.5, "color": m.GREY_B})
        a2 = m.Arrow(gnn.get_bottom(), fusion.get_top(), buff=0.15, **{"stroke_width": 1.5, "color": m.GREY_B})

        self.play(m.FadeIn(cnn), m.Write(cnn_sub))
        self.play(m.FadeIn(gnn), m.Write(gnn_sub))
        self.play(m.GrowArrow(a1))
        self.play(m.FadeIn(fusion), m.Write(fusion_eq), m.GrowArrow(a2))
        self.wait(0.5)

        # Hyperparameters
        hp = small("Hyperparameters (Table 2): LR 0.001, 28 epochs, batch 32, k=5, hidden 128→64", font_size=14, color=m.GREY_B)
        hp.to_edge(m.DOWN, buff=0.9)
        self.play(m.Write(hp))

        # Headline numbers
        nums = m.Text("Reported: 98.0% accuracy  |  κ 0.960  |  F1 0.963  (APTOS 2019, binary rDR)", font_size=16, color=AMBER, weight=m.BOLD)
        nums.to_edge(m.DOWN, buff=0.3)
        self.play(m.Write(nums))
        self.wait(2.5)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])
