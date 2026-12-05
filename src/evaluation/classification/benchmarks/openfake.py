"""Convert OpenFake real/fake annotations to classification GT."""

from ..ground_truth import convert_parquet, parquet_parser


def main():
    args = parquet_parser(__doc__).parse_args()
    convert_parquet(args, label_ids={"real": 0, "fake": 1})


if __name__ == "__main__":
    main()
