"""Writes the images of README.md into figures/readme, from the engine.

    python scripts/readme_figures.py

Every image comes from build/cg_engine. The scenes of the band are rendered with --out, which
needs no window, and the view of the window with --shot under SDL_VIDEODRIVER=offscreen, which
needs no display. hero.jpg puts six scenes in a row under their names, viewer.jpg is the window
with the ray tracer, and social-preview.jpg is the 1280 x 640 card that GitHub shows where the
repository is linked (Settings, Social preview), with the logo of figures/utdt_logo_ink.pdf
rendered by pypdfium2. The labels use Montserrat from the TeX installation. The tracers stop at
their sample limit, so the whole script takes about a minute.
"""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
OUT = ROOT / "figures" / "readme"
INK, INK2, ACCENT = "#2b2b2d", "#5e5e63", "#820a32"
SIDE = 900

# The scenes of the band, each with its scene, its settings and its camera.
TRACE = ["--set", "renderer=ray-tracer", "--set", "samples.per-frame=16", "--set", "samples.limit=256"]
PATHS = ["--set", "renderer=path-tracer", "--set", "samples.per-frame=32", "--set", "samples.limit=2048"]
SCENES = [
    ("Rasterization", ["--scene", "showcase", "--set", "target=0.1,0.6,-0.4", "--set", "distance=7.4",
                       "--set", "azimuth=80", "--set", "elevation=16"]),
    ("Surfaces", ["--scene", "shapes", "--set", "raster.lines=silhouettes-and-creases", "--set", "target=0,0.45,-0.35",
                  "--set", "distance=13", "--set", "elevation=32"]),
    ("Regions", ["--scene", "shapes", "--set", "target=-3.3,0.5,-1.6", "--set", "distance=3.4", "--set", "azimuth=60",
                 "--set", "elevation=28", "--set", "cube.subdivision=0", "--pick", "0.5,0.3", "--set",
                 "selection.material=teal", "--assign", "--pick", "0.38,0.6", "--set", "selection.material=gold",
                 "--assign", "--pick", "0.66,0.6", "--set", "selection.material=glaze", "--assign", "--deselect"]),
    ("Ray tracing", ["--scene", "optics", *TRACE, "--set", "target=0.1,0.55,-0.4", "--set", "distance=6.8"]),
    ("Distribution", ["--scene", "showcase", *TRACE, "--set", "chrome.gloss=0.5", "--set", "aperture=0.25",
                      "--set", "target=-0.1,0.6,-0.4", "--set", "distance=6.8", "--set", "azimuth=120",
                      "--set", "elevation=14", "--set", "focus-distance=6.4", "--set", "light1.angular-radius=4"]),
    ("Path tracing", ["--scene", "Cornell box", *PATHS, "--set", "target=0,2,-0.4", "--set", "distance=8.6"]),
]


def font_dir() -> Path:
    """Folder of the Montserrat fonts of the TeX installation, where kpsewhich finds them or in
    the TinyTeX tree of the home directory."""
    tool = shutil.which("kpsewhich")
    if tool:
        found = subprocess.run([tool, "Montserrat-Regular.otf"], capture_output=True, text=True).stdout.strip()
        if found:
            return Path(found).parent
    for tree in (Path.home() / ".local" / "share" / "TinyTeX", Path.home() / ".TinyTeX"):
        folder = tree / "texmf-dist" / "fonts" / "opentype" / "public" / "montserrat"
        if any(folder.glob("Montserrat-*.otf")):
            return folder
    raise SystemExit("Montserrat was not found (tlmgr install montserrat)")


def font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(font_dir() / f"Montserrat-{weight}.otf"), size)


def render(args: list, size: str, whole: bool = False) -> Image.Image:
    """The scene alone, or the whole window."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "image.png"
        env = dict(os.environ, SDL_VIDEODRIVER="offscreen")
        command = [str(BUILD / "cg_engine"), *args, "--size", size, "--shot" if whole else "--out", str(path)]
        subprocess.run(command, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
        return Image.open(path).convert("RGB")


def flat(im: Image.Image) -> Image.Image:
    """The image on white, without alpha."""
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def save(im: Image.Image, name: str, width=None, quality: int = 88):
    im = flat(im)
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    path = OUT / name
    im.save(path, quality=quality, optimize=True, progressive=True)
    print(f"{path.relative_to(ROOT)}: {im.width} x {im.height}, {path.stat().st_size // 1024} KB")


def pdf_page(path: Path, width: int) -> Image.Image:
    import pypdfium2 as pdfium
    page = pdfium.PdfDocument(str(path))[0]
    return page.render(scale=width / page.get_size()[0]).to_pil()


def band(tiles: list, side: int, gap: int, head: int, size: int) -> Image.Image:
    """The scenes in a row on white, each under its name."""
    sheet = Image.new("RGB", (len(tiles) * side + (len(tiles) - 1) * gap, head + side), "white")
    draw = ImageDraw.Draw(sheet)
    for k, (name, im) in enumerate(tiles):
        x = k * (side + gap)
        draw.text((x + side / 2, 0), name, font=font("SemiBold", size), fill=INK, anchor="ma")
        sheet.paste(im.resize((side, side), Image.LANCZOS), (x, head))
    return sheet


def card(tiles: list) -> Image.Image:
    """The social card, laid out as those of the other repositories, with the title and the author
    over the band of scenes."""
    canvas = Image.new("RGB", (1280, 640), "white")
    draw = ImageDraw.Draw(canvas)
    left, right = 46, 1234
    draw.text((left, 70), "Computer graphics", font=font("Bold", 58), fill=INK)
    draw.text((left, 134), "in C++", font=font("Bold", 58), fill=ACCENT)
    draw.rectangle((left, 214, left + 236, 218), fill=ACCENT)
    for k, line in enumerate(("A rendering engine in Vulkan with a rasterizer, a ray tracer",
                              "and a path tracer that run on the GPU")):
        draw.text((left, 234 + 22 * k), line, font=font("Regular", 16), fill=INK2)
    logo = flat(pdf_page(ROOT / "figures" / "utdt_logo_ink.pdf", 304))
    canvas.paste(logo, (right - logo.width, 92))
    draw.text((right, 150), "Computer Graphics", font=font("Regular", 16), fill=INK2, anchor="ra")
    draw.text((right, 184), "Lucas Allara", font=font("SemiBold", 22), fill=ACCENT, anchor="ra")
    draw.text((right, 214), "December 2026", font=font("Regular", 16), fill=INK2, anchor="ra")
    row = band(tiles, 178, 22, 28, 16)
    canvas.paste(row, ((1280 - row.width) // 2, 336))
    return canvas


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = [(name, render(args, f"{SIDE}x{SIDE}")) for name, args in SCENES]
    save(band(tiles, 300, 24, 48, 26), "hero.jpg", 1800)
    window = ["--scene", "optics", *TRACE[:4], "--set", "samples.limit=64"]
    save(render(window, "1600x900", whole=True), "viewer.jpg", 1400)
    save(card(tiles), "social-preview.jpg", None, 90)


if __name__ == "__main__":
    main()
