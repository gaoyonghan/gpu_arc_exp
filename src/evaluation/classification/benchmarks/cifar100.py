"""Convert CIFAR-100 Parquet or Arrow labels to classification GT."""

from ..ground_truth import convert_parquet, parquet_parser


def main():
    args = parquet_parser(__doc__).parse_args()
    convert_parquet(args, columns=("fine_label",), image_column="img")


if __name__ == "__main__":
    main()
