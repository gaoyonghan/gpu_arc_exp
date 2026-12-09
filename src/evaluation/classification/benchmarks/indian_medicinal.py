"""Convert indian medicinal Parquet annotations using the published label IDs."""

from ..ground_truth import convert_parquet, parquet_parser


def main():
    args = parquet_parser(__doc__).parse_args()
    convert_parquet(args)


if __name__ == "__main__":
    main()
