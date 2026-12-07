"""按官方验证包的命名规则，将 RGB 对应到米制深度数组和传感器有效掩码，写出 GT 清单。"""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Index the extracted official DIODE validation set"
    )
    parser.add_argument("--val-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for image in sorted(args.val_dir.rglob("*.png")):
        depth = image.with_name(image.stem + "_depth.npy")
        mask = image.with_name(image.stem + "_depth_mask.npy")
        for path in (depth, mask):
            if not path.is_file():
                raise FileNotFoundError(path)
        rows.append(
            dict(
                sample_id=image.relative_to(args.val_dir).as_posix(),
                depth_path=os.path.relpath(depth, args.output.parent),
                mask_path=os.path.relpath(mask, args.output.parent),
            )
        )
    if not rows:
        raise ValueError("No DIODE images found")
    args.output.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
