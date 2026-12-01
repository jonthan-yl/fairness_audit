"""Build slides/slides.pptx from results/results.json and figures/. Speaker notes = recording script."""
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from PIL import Image

HERE = Path(__file__).resolve().parents[1]
FIG = HERE / "figures"
R = json.loads((HERE / "results" / "results.json").read_text(encoding="utf8"))
CONTENT = json.loads((HERE / "slides" / "content_filled.json").read_text(encoding="utf8"))

INK, INK2, ACC, SURF = RGBColor(0x0b, 0x0b, 0x0b), RGBColor(0x52, 0x51, 0x4e), RGBColor(0x2a, 0x78, 0xd6), RGBColor(0xf4, 0xf3, 0xef)
W, H = Inches(13.333), Inches(7.5)
prs = Presentation(); prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def text(slide, x, y, w, h, paras, size=20, color=INK, bold=False):
    tb = slide.shapes.add_textbox(x, y, w, h); tf = tb.text_frame; tf.word_wrap = True
    for i, p in enumerate(paras if isinstance(paras, list) else [paras]):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        bullet = p.startswith("• ")
        run = para.add_run(); run.text = p
        run.font.size = Pt(size); run.font.color.rgb = color; run.font.bold = bold; run.font.name = "Segoe UI"
        para.space_after = Pt(10 if bullet else 6)
    return tb


def header(slide, title, kicker=None):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), H)
    bar.fill.solid(); bar.fill.fore_color.rgb = ACC; bar.line.fill.background()
    if kicker:
        text(slide, Inches(0.6), Inches(0.35), Inches(12), Inches(0.4), kicker.upper(), 12, ACC, True)
    text(slide, Inches(0.6), Inches(0.65), Inches(12.2), Inches(1.0), title, 30, INK, True)


def picture(slide, path, x, y, max_w, max_h):
    iw, ih = Image.open(path).size
    s = min(max_w / iw, max_h / ih)
    slide.shapes.add_picture(str(path), int(x + (max_w - iw * s) / 2), y, int(iw * s), int(ih * s))


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


for sd in CONTENT:
    s = prs.slides.add_slide(BLANK)
    if sd.get("type") == "title":
        bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H); bg.fill.solid(); bg.fill.fore_color.rgb = SURF
        bg.line.fill.background()
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(2.2), Inches(1.2), Inches(0.08))
        bar.fill.solid(); bar.fill.fore_color.rgb = ACC; bar.line.fill.background()
        text(s, Inches(0.8), Inches(2.5), Inches(11.5), Inches(2), sd["title"], 40, INK, True)
        text(s, Inches(0.8), Inches(4.4), Inches(11.5), Inches(1), sd["subtitle"], 20, INK2)
        text(s, Inches(0.8), Inches(6.2), Inches(11.5), Inches(0.6), sd["footer"], 14, INK2)
    else:
        header(s, sd["title"], sd.get("kicker"))
        fig = sd.get("figure")
        if fig and not (FIG / fig).exists():
            fig = None
            sd.setdefault("bullets", ["[figure pending]"])
        if fig and sd.get("bullets"):
            text(s, Inches(0.6), Inches(1.9), Inches(4.6), Inches(5.2), sd["bullets"], 17, INK)
            picture(s, FIG / fig, Inches(5.4), Inches(1.9), Inches(7.6), Inches(5.2))
        elif fig:
            picture(s, FIG / fig, Inches(0.6), Inches(1.9), Inches(12.1), Inches(4.6))
            if sd.get("caption"):
                text(s, Inches(0.6), Inches(6.6), Inches(12.1), Inches(0.7), sd["caption"], 15, INK2)
        else:
            text(s, Inches(0.6), Inches(1.9), Inches(12.1), Inches(5.3), sd.get("bullets") or [sd.get("caption", "")], 20, INK)
    notes(s, sd.get("notes", ""))

prs.save(HERE / "slides" / "slides.pptx")
print("wrote slides/slides.pptx,", len(CONTENT), "slides")
