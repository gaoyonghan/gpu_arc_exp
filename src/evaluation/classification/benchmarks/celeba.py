"""Convert published celeba attribute columns to classification GT."""

from ..ground_truth import convert_parquet, parquet_parser


def main():
    parser = parquet_parser(__doc__)
    parser.add_argument("--attributes", nargs="+", default=["Attractive"])
    args = parser.parse_args()
    convert_parquet(args, columns=args.attributes, image_column="image")


if __name__ == "__main__":
    main()
