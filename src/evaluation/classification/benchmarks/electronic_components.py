"""Convert qipchip31/electronic_components Parquet labels to classification GT."""

from ..ground_truth import convert_parquet, parquet_parser


def main():
    args = parquet_parser(__doc__).parse_args()
    convert_parquet(args)


if __name__ == "__main__":
    main()
