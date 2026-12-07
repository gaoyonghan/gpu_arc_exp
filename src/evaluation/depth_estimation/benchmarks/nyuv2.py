"""公开包将 RGB 和深度 PNG 混放。按三列清单提取第一列生成 RGB 索引，第二列生成原始深度 GT 索引。"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root
    images, targets = [], []
    for line in (root / "filename_list_test.txt").read_text().splitlines():
        if line.strip():
            rgb, raw_depth, _filled = line.split()
            images.append(rgb)
            targets.append(json.dumps({"sample_id": rgb, "depth_path": raw_depth}))
    (root / "images.txt").write_text("\n".join(images) + "\n")
    (root / "ground_truth.jsonl").write_text("\n".join(targets) + "\n")


if __name__ == "__main__":
    main()
