"""Convert ImageIN illustrated/not-illustrated annotations to classification GT."""

from ..ground_truth import convert_parquet, parquet_parser


def main():
    args = parquet_parser(__doc__).parse_args()
    convert_parquet(
        args,
        columns=("choice",),
        image_column="loaded_image",
        label_ids={"not-illustrated": 0, "illustrated": 1},
    )


if __name__ == "__main__":
    main()
