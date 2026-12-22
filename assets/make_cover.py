"""Draw the project cover. Everything essential sits in the centre square used for thumbnails."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SCALE = 2  # Draw large, then shrink for smooth edges.
W, H = 1280, 640
BLUE, SKY, PAPER, INK = '#0ca5e9', '#6bd3f8', '#fffffb', '#08080f'


def font(name, size):
    return ImageFont.truetype(name, size * SCALE)


def draw():
    image = Image.new('RGB', (W * SCALE, H * SCALE), BLUE)
    d = ImageDraw.Draw(image)

    def box(x0, y0, x1, y1, fill, radius=0):
        d.rounded_rectangle([v * SCALE for v in (x0, y0, x1)] + [y1 * SCALE], radius * SCALE, fill)

    def text(x, y, value, face, fill=INK, anchor='mm'):
        d.text((x * SCALE, y * SCALE), value, font=face, fill=fill, anchor=anchor)

    # Corner blocks, mirrored left and right.
    for x0, y0, x1, y1 in [(0, 0, 400, 40), (0, 40, 100, 80), (0, 80, 50, 160),
                           (0, 550, 170, 590), (0, 590, 370, 640)]:
        box(x0, y0, x1 - 1 / SCALE, y1 - 1 / SCALE, SKY)
        box(W - x1, y0, W, y1 - 1 / SCALE, SKY)
    # Stepped paper panel.
    for inset, top, bottom in [(290, 96, 536), (200, 128, 536), (140, 160, 536), (90, 200, 496)]:
        box(inset, top, W - inset, bottom, PAPER)

    bold = font('arialbd.ttf', 18)
    box(66, 22, 306, 66, '#ffffff', 22)
    text(186, 44, 'Dataset    Model    Docs', bold)
    box(1034, 22, 1174, 66, '#000000', 22)
    text(1104, 44, 'Open ML', bold, '#ffffff')

    headline = font('georgiai.ttf', 98)
    for y, line in [(186, 'Reliable ML'), (286, 'ships with'), (386, 'telemetry')]:
        text(W / 2, y, line, headline)
    text(W / 2, 466, 'TrainGuard-10M', font('arialbd.ttf', 40))
    text(W / 2, 508, '10 million synthetic rows', font('arial.ttf', 28))
    text(W / 2, 582, 'Created and maintained by Zubair Hussain', font('arialbd.ttf', 20), '#ffffff')
    return image.resize((W, H), Image.LANCZOS)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    cover = draw()
    cover.save(root / 'docs' / 'cover.png', optimize=True)
    # Kaggle's client crops from the top left at exactly this size.
    cover.resize((560, 280), Image.LANCZOS).save(root / 'kaggle' / 'dataset' / 'dataset-cover-image.png', optimize=True)
