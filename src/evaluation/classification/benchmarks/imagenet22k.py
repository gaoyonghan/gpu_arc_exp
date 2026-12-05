"""Convert extracted imagenet22k synset folders using the vocabulary of the selected release."""

from ..ground_truth import convert_synset_folders


def main():
    convert_synset_folders(__doc__)


if __name__ == "__main__":
    main()
