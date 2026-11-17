"""
Scene 3: Replication Results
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


class Scene3ReplicationResults(m.Scene):
    def construct(self):
        ttl = title_text("Replication Results (733 Unseen APTOS Scans)", font_size=28)
        ttl.to_edge(m.UP, buff=0.35)
        self.play(m.Write(ttl))

        # Results table
        hdr = m.VGroup(
            m.Text("Method", font_size=16, weight=m.BOLD, color=m.GREY_B),
            m.Text("Accuracy", font_size=16, weight=m.BOLD, color=m.GREY_B),
            m.Text("Kappa", font_size=16, weight=m.BOLD, color=m.GREY_B),
        )
        rows_data = [
            ("DenseNet121 standalone (CNN only)", "91.95%", "0.839", m.WHITE),
            ("2-Layer GCN (graph only)", "97.54%", "0.951", GREEN),
            ("DRdiag adaptive fusion (replicated)", "96.59%", "0.932", GREEN),
            ("Zedadra et al. (published)", "98.00%", "0.960", AMBER),
        ]
        col_x = [-5.4, 1.0, 4.0]
        header_y = 1.2
        row_ys = [0.6, 0.0, -0.6, -1.2]

        hdr_grp = m.VGroup(*[hdr[i].move_to(m.RIGHT * col_x[i] + m.UP * header_y, aligned_edge=m.LEFT) for i in range(3)])
        rule = m.Line(m.LEFT * 6.4, m.RIGHT * 6.4, stroke_width=0.8, color=m.GREY_D).shift(m.UP * 0.9)

        self.play(m.Write(hdr_grp), m.Create(rule))

        row_group = m.VGroup()
        for (method, acc, kappa, col), y in zip(rows_data, row_ys):
            row_group.add(m.VGroup(
                m.Text(method, font_size=15, color=col).move_to(m.RIGHT * col_x[0] + m.UP * y, aligned_edge=m.LEFT),
                m.Text(acc, font_size=15, color=col).move_to(m.RIGHT * col_x[1] + m.UP * y, aligned_edge=m.LEFT),
                m.Text(kappa, font_size=16, color=col).move_to(m.RIGHT * col_x[2] + m.UP * y, aligned_edge=m.LEFT),
            ))
        for row in row_group:
            self.play(m.FadeIn(row, shift=m.RIGHT * 0.1), run_time=0.35)

        note = small("Key: the graph component (97.54%) drives the 98% claim; CNN alone is only 92%", font_size=15).set_color(AMBER)
        note.to_edge(m.DOWN, buff=0.5)
        self.play(m.Write(note))
        self.wait(3.0)
        self.play(*[m.FadeOut(mob) for mob in self.mobjects])
