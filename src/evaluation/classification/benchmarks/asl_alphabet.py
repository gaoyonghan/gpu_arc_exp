"""Convert asl alphabet class directories to classification GT."""

from ..ground_truth import convert_class_folders

CLASS_NAMES = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
    "M",
    "N",
    "O",
    "P",
    "Q",
    "R",
    "S",
    "T",
    "U",
    "V",
    "W",
    "X",
    "Y",
    "Z",
    "del",
    "nothing",
    "space",
)


def main():
    convert_class_folders(__doc__, CLASS_NAMES)


if __name__ == "__main__":
    main()
