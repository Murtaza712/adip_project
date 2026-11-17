"""
Scene 4: Replication Critique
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
RED   = "#EF4444"
GREY  = "#9CA3AF"


class Scene4Critique(m.Scene):
    def construct(self):
        ttl = title_text("Replication Critique: why 98% is not what it seems", font_size=28)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        # Critique 1: transductive patient graph
        c1 = m.Text("1.  Transductive patient graph", font_size=22, weight=m.BOLD, color=m.WHITE)
        c1.shift(m.UP * 1.8 + m.LEFT * 2.0)
        c1_body = body("Test patients are in the k-NN graph.\nThe GNN propagates labels through\n2-3 hops of neighbors.", font_size=17).next_to(c1, m.DOWN, aligned_edge=m.LEFT, buff=0.2)
        self.play(m.Write(c1))
        self.play(m.FadeIn(c1_body, shift=m.UP * 0.1))
        self.wait(0.6)

        dv = m.Line(m.LEFT * 5.0, m.RIGHT * 5.0, stroke_width=0.8, color=m.GREY_D).next_to(c1_body, m.DOWN, buff=0.4).set_x(0)
        self.play(m.Create(dv))

        # Critique 2: binary illusion
        c2 = m.Text("2.  The binary illusion", font_size=22, weight=m.BOLD, color=AMBER)
        c2.next_to(dv, m.DOWN, buff=0.3).to_edge(m.LEFT, buff=1.0)
        self.play(m.Write(c2))

        bar_grp = m.VGroup(
            m.Rectangle(width=4.5, height=0.5, fill_color=GREEN, fill_opacity=0.85, stroke_width=0),
            m.Rectangle(width=1.5, height=0.5, fill_color=RED, fill_opacity=0.85, stroke_width=0),
        ).arrange(m.RIGHT, buff=0).next_to(c2, m.DOWN, buff=0.3, aligned_edge=m.LEFT)

        bar_note = small("Normal (Stage 0)  vs.  Any DR (Stages 1-4)  ->  98.0% accuracy", font_size=15).set_color(m.GREY_B)
        bar_note.next_to(bar_grp, m.DOWN, buff=0.2, aligned_edge=m.LEFT)

        self.play(m.GrowFromEdge(bar_grp[0], m.LEFT), m.GrowFromEdge(bar_grp[1], m.RIGHT), run_time=0.8)
        self.play(m.Write(bar_note))
        self.wait(0.6)

        gap_txt = small("Real clinical need: 5-stage fine-grained grading", font_size=15).set_color(AMBER)
        gap_txt.next_to(bar_note, m.DOWN, buff=0.4, aligned_edge=m.LEFT)
        self.play(m.Write(gap_txt))
        self.wait(1.0)

        # Transition to 5-stage reality
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])
        ttl2 = title_text("5-Stage Reality vs. Binary Shortcut", font_size=28)
        ttl2.to_edge(m.UP, buff=0.4)
        self.play(m.Write(ttl2))

        stage_colors = [GREEN, "#84CC16", AMBER, "#F97316", RED]
        thumbs = m.VGroup()
        for i in range(5):
            img = m.ImageMobject(asset("01_original.png"))
            img.scale_to_fit_height(1.6)
            lbl = small(f"Stage {i}", font_size=13).set_color(stage_colors[i])
            thumbs.add(m.VGroup(img, lbl).arrange(m.DOWN, buff=0.15))
        thumbs.arrange(m.RIGHT, buff=0.3).shift(m.DOWN * 0.2)
        for thumb in thumbs:
            self.play(m.FadeIn(thumb, shift=m.UP * 0.2), run_time=0.35)

        result = body("5-Stage Exact Match: ~28% (ODIR audit)   Adjacent +/-1: ~60%", font_size=17).set_color(AMBER)
        result.to_edge(m.DOWN, buff=0.9)
        self.play(m.Write(result))

        moe_note = small("This gap motivates the novel contribution: Region-Panel", font_size=14).set_color(m.GREY_B)
        moe_note.next_to(result, m.DOWN, buff=0.3)
        self.play(m.Write(moe_note))
        self.wait(3.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])
