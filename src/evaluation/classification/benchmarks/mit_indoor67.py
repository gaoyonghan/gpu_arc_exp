"""Convert MIT Indoor67 TrainImages.txt or TestImages.txt relative to Images/."""

import argparse
from pathlib import Path

from ..ground_truth import write_gt

CLASS_NAMES = (
    "airport_inside",
    "artstudio",
    "auditorium",
    "bakery",
    "bar",
    "bathroom",
    "bedroom",
    "bookstore",
    "bowling",
    "buffet",
    "casino",
    "children_room",
    "church_inside",
    "classroom",
    "cloister",
    "closet",
    "clothingstore",
    "computerroom",
    "concert_hall",
    "corridor",
    "deli",
    "dentaloffice",
    "dining_room",
    "elevator",
    "fastfood_restaurant",
    "florist",
    "gameroom",
    "garage",
    "greenhouse",
    "grocerystore",
    "gym",
    "hairsalon",
    "hospitalroom",
    "inside_bus",
    "inside_subway",
    "jewelleryshop",
    "kindergarden",
    "kitchen",
    "laboratorywet",
    "laundromat",
    "library",
    "livingroom",
    "lobby",
    "locker_room",
    "mall",
    "meeting_room",
    "movietheater",
    "museum",
    "nursery",
    "office",
    "operating_room",
    "pantry",
    "poolinside",
    "prisoncell",
    "restaurant",
    "restaurant_kitchen",
    "shoeshop",
    "stairscase",
    "studiomusic",
    "subway",
    "toystore",
    "trainstation",
    "tv_studio",
    "videostore",
    "waitingroom",
    "warehouse",
    "winecellar",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    classes = {name: i for i, name in enumerate(CLASS_NAMES)}
    images = (
        Path(line.strip())
        for line in args.split_file.read_text().splitlines()
        if line.strip()
    )
    write_gt(
        ((p.with_suffix("").as_posix(), classes[p.parent.name]) for p in images),
        args.output,
    )


if __name__ == "__main__":
    main()
