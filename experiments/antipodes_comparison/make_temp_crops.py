"""Create zoomed / un-mirrored inspection crops strictly inside OS temp for direct reading."""

from __future__ import annotations

from pathlib import Path
import tempfile

from PIL import Image, ImageOps


def main() -> None:
    tmp_dir = Path(tempfile.gettempdir()) / "antipodes_imgs"
    crop_dir = tmp_dir / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    # 1. Antipodes5.jpg (Copy 1 K4, backlit rear view -> mirror horizontally, crop K4 band)
    with Image.open(tmp_dir / "Antipodes5.jpg") as im:
        w, h = im.size
        mir = ImageOps.mirror(im)
        # K4 Copy 1 is roughly y in 0.35..0.60
        box = (0, int(h * 0.32), w, int(h * 0.62))
        mir.crop(box).save(crop_dir / "copy1_backlit_Antipodes5_mirrored.png")
        print("Antipodes5 crop box (after horizontal mirror):", box, "from", (w, h))

    # 2. Antipodes1.jpg (Copy 2 K4, backlit rear view -> mirror horizontally, crop K4 band)
    with Image.open(tmp_dir / "Antipodes1.jpg") as im:
        w, h = im.size
        mir = ImageOps.mirror(im)
        # K4 Copy 2 is roughly y in 0.42..0.72
        box = (0, int(h * 0.40), w, int(h * 0.72))
        mir.crop(box).save(crop_dir / "copy2_backlit_Antipodes1_mirrored.png")
        print("Antipodes1 crop box (after horizontal mirror):", box, "from", (w, h))

    # 3. Antipodes6.jpg (Copy 2 K4, front right/middle view -> crop K4 band)
    with Image.open(tmp_dir / "Antipodes6.jpg") as im:
        w, h = im.size
        box = (0, int(h * 0.25), w, int(h * 0.65))
        im.crop(box).save(crop_dir / "copy2_front_right_Antipodes6.png")
        print("Antipodes6 crop box:", box, "from", (w, h))

    # 4. Antipodes8.jpg (Copy 2 K4, front left view -> crop K4 band)
    with Image.open(tmp_dir / "Antipodes8.jpg") as im:
        w, h = im.size
        box = (int(w * 0.12), int(h * 0.42), int(w * 0.75), int(h * 0.72))
        im.crop(box).save(crop_dir / "copy2_front_left_Antipodes8.png")
        print("Antipodes8 crop box:", box, "from", (w, h))

    # 5. Kryptos2Large.jpg (1992 or 1997 outdoor view -> crop English panel Copy 1 & Copy 2)
    with Image.open(tmp_dir / "Kryptos2Large.jpg") as im:
        w, h = im.size
        box = (int(w * 0.60), int(h * 0.40), int(w * 0.92), int(h * 0.90))
        im.crop(box).save(crop_dir / "kryptos2large_english_panel.png")
        print("Kryptos2Large crop box:", box, "from", (w, h))


if __name__ == "__main__":
    main()
