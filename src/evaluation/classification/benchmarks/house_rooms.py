"""Convert house rooms class directories to classification GT."""

from ..ground_truth import convert_class_folders


CLASS_NAMES = ('Bathroom', 'Bedroom', 'Dinning', 'Kitchen', 'Livingroom')


def main():
    convert_class_folders(__doc__, CLASS_NAMES)


if __name__ == "__main__":
    main()
