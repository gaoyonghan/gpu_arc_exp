"""Convert published fairface attribute columns to classification GT."""

from ..ground_truth import convert_parquet, parquet_parser


def main():
    parser = parquet_parser(__doc__)
    parser.add_argument(
        "--attributes",
        nargs="+",
        choices=("age", "gender", "race"),
        default=["age", "gender", "race"],
    )
    args = parser.parse_args()
    convert_parquet(args, columns=args.attributes, image_column="image")


if __name__ == "__main__":
    main()
