"""Convert cafe style class directories to classification GT."""

from ..ground_truth import convert_class_folders


CLASS_NAMES = ('3d', 'anime', 'manga_like', 'other', 'real_life')


def main():
    convert_class_folders(__doc__, CLASS_NAMES)


if __name__ == "__main__":
    main()
