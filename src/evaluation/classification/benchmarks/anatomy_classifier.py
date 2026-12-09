"""Convert anatomy classifier class directories to classification GT."""

from ..ground_truth import convert_class_folders

CLASS_NAMES = (
    "Realistic_Bad_Anatomy",
    "Realistic_Good_Anatomy",
    "Unrealistic_Bad_Anatomy",
    "Unrealistic_Good_Anatomy",
)


def main():
    convert_class_folders(__doc__, CLASS_NAMES)


if __name__ == "__main__":
    main()
