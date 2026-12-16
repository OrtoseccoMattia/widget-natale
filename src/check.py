"""Anteprime di controllo: rettangoli semitrasparenti al posto dei testi + statistiche delle zone."""
import os
import sys

from PIL import Image

from common import OUT, check_preview, zone_stats

BOXES = {
    "orologio-small": [(0.08, 0.08, 0.7, 0.3), (0.08, 0.33, 0.5, 0.42)],
    "orologio-medium": [(0.05, 0.1, 0.45, 0.42), (0.05, 0.46, 0.4, 0.54), (0.05, 0.58, 0.45, 0.66)],
    "orologio-large": [(0.06, 0.04, 0.6, 0.17), (0.06, 0.19, 0.45, 0.23), (0.06, 0.25, 0.5, 0.28)],
    "countdown-small": [(0.1, 0.1, 0.55, 0.5), (0.08, 0.7, 0.6, 0.8), (0.08, 0.84, 0.5, 0.92)],
    "countdown-medium": [(0.1, 0.2, 0.4, 0.8), (0.57, 0.38, 0.9, 0.5), (0.57, 0.68, 0.9, 0.78), (0.57, 0.84, 0.93, 0.9)],
    "countdown-large": [(0.1, 0.12, 0.42, 0.42), (0.55, 0.28, 0.78, 0.36), (0.55, 0.4, 0.75, 0.45), (0.12, 0.62, 0.88, 0.94)],
    "dev-small": [(0.06, 0.06, 0.4, 0.16), (0.06, 0.24, 0.8, 0.36), (0.06, 0.44, 0.8, 0.56), (0.06, 0.64, 0.8, 0.76)],
    "dev-medium": [(0.04, 0.14, 0.47, 0.3), (0.04, 0.38, 0.47, 0.54), (0.04, 0.62, 0.47, 0.78),
                   (0.53, 0.14, 0.9, 0.3), (0.53, 0.38, 0.9, 0.54), (0.53, 0.62, 0.9, 0.78)],
    "dev-large": [(0.04, 0.04, 0.31, 0.28), (0.35, 0.04, 0.62, 0.28), (0.66, 0.04, 0.93, 0.28),
                  (0.05, 0.33, 0.95, 0.59), (0.05, 0.64, 0.95, 0.72), (0.05, 0.74, 0.95, 0.82),
                  (0.05, 0.84, 0.95, 0.92)],
    "musica-small": [(0.06, 0.06, 0.4, 0.4), (0.06, 0.48, 0.8, 0.58), (0.06, 0.62, 0.6, 0.7)],
    "musica-medium": [(0.04, 0.08, 0.38, 0.92), (0.44, 0.14, 0.7, 0.22), (0.44, 0.28, 0.9, 0.4),
                      (0.44, 0.44, 0.75, 0.52), (0.44, 0.62, 0.85, 0.7), (0.44, 0.76, 0.85, 0.84)],
    "musica-large": [(0.05, 0.03, 0.28, 0.25), (0.32, 0.06, 0.75, 0.14), (0.32, 0.17, 0.6, 0.22),
                     (0.05, 0.32, 0.9, 0.42), (0.05, 0.44, 0.9, 0.54), (0.05, 0.56, 0.9, 0.66),
                     (0.05, 0.68, 0.9, 0.78), (0.05, 0.82, 0.72, 0.86), (0.05, 0.88, 0.6, 0.92), (0.05, 0.94, 0.5, 0.97)],
}

if __name__ == "__main__":
    tmp = sys.argv[1]
    previews = []
    for name, boxes in BOXES.items():
        src = os.path.join(OUT, name + ".png")
        out = os.path.join(tmp, name + "-check.png")
        check_preview(src, boxes, out)
        previews.append(out)
        st = zone_stats(src, boxes)
        worst = max(st, key=lambda s: s[1])
        print(f"{name:18s} {os.path.getsize(src)//1024:4d}KB  box (media, dev.std, p99): peggiore {worst}")
    # foglio unico
    for group in ("orologio", "countdown", "dev", "musica"):
        ims = [Image.open(p) for p in previews if os.path.basename(p).startswith(group)]
        H = 540
        ims = [im.resize((int(im.width * H / im.height), H)) for im in ims]
        sheet = Image.new("RGB", (sum(i.width for i in ims) + 20 * (len(ims) - 1), H), (128, 128, 128))
        x = 0
        for im in ims:
            sheet.paste(im, (x, 0))
            x += im.width + 20
        sheet.save(os.path.join(tmp, f"sheet-{group}.png"))
