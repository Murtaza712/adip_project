"""
Scene 1: Motivation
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

RED = "#EF4444"
GREEN = "#22C55E"


class Scene1Motivation(m.Scene):
    def construct(self):
        ttl = title_text("Motivation")
        ttl.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl))
        self.wait(0.8)

        # Numbered points, centered under the title
        points = m.VGroup(
            m.Text("1.  CNNs classify fundus as black boxes", font_size=20, color=m.LIGHT_GREY),
            m.Text("no explanation of where or why", font_size=17, color=m.GREY_B),
            m.Text("2.  First attempt: GNN on vascular topology", font_size=20, color=m.LIGHT_GREY),
            m.Text("classical DIP → vessel skeleton → GATv2", font_size=17, color=m.GREY_B),
            m.Text("3.  Result: 27.97% exact / 59.05% adjacent (ODIR-5K)", font_size=20, color=RED),
            m.Text("vessel topology alone isn't discriminative enough", font_size=17, color=m.GREY_B),
            m.Text("4.  Insight: CNN features carry lesion info", font_size=20, color=m.LIGHT_GREY),
            m.Text("(microaneurysms, exudates) that topology can't encode", font_size=17, color=m.GREY_B),
            m.Text("5.  Direction: study DRdiag (Zedadra et al.) →", font_size=20, color=GREEN),
            m.Text("replicate → critique → build better", font_size=20, color=GREEN),
        ).arrange(m.DOWN, buff=0.12)
        points.move_to(m.ORIGIN).shift(m.UP * 0.9)

        for p in points:
            self.play(m.FadeIn(p, shift=m.RIGHT * 0.1), run_time=0.35)

        # Bottom: horizontal chain fundus -> CNN box -> "?"
        fundus = m.ImageMobject(os.path.join(
            _HERE, "..", "02_Paper_Replication_Zedadra2025", "dataset",
            "aptos2019", "colored_images", "No_DR", "00cc2b75cddd.png"))
        fundus.scale_to_fit_height(1.7)
        cap = small("Fundus photograph", font_size=13).next_to(fundus, m.UP, buff=0.12)

        blackbox = m.Square(side_length=1.5, fill_color="#1A1A1A", fill_opacity=1.0,
                            stroke_color=m.GREY_B, stroke_width=1.2)
        bb_lbl = m.Text("CNN", font_size=22, weight=m.BOLD, color=m.WHITE)

        qmark = m.Text("?", font_size=32, weight=m.BOLD, color=RED)

        chain = m.VGroup(
            m.VGroup(fundus, cap),
            m.Text("→", font_size=30, color=m.GREY_B),
            m.VGroup(blackbox, bb_lbl),
            m.Text("→", font_size=30, color=m.GREY_B),
            qmark,
        ).arrange(m.RIGHT, buff=0.6)
        chain.to_edge(m.DOWN, buff=0.5)
        # vertically center the image/box/label in the chain
        blackbox.move_to(bb_lbl.get_center())
        fundus_row_y = chain.get_y()
        fundus.move_to(fundus.get_center()).set_y(blackbox.get_y())
        cap.set_y(blackbox.get_y() + fundus.height / 2 + 0.25)

        self.play(m.FadeIn(fundus), m.Write(cap))
        self.play(m.FadeIn(blackbox), m.Write(bb_lbl))
        self.play(m.FadeIn(chain[1]))
        self.play(m.FadeIn(chain[3]))
        self.play(m.FadeIn(qmark, scale=1.4))

        self.wait(4.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])
