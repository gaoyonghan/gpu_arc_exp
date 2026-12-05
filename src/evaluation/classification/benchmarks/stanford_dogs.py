"""Convert Stanford Dogs Parquet labels to model class IDs."""

from ..ground_truth import convert_parquet, parquet_parser


MODEL_CLASS_IDS = (
    71, 88, 4, 7, 87, 81, 111, 34, 26, 3, 41, 30, 119, 50, 90, 19, 23, 39, 76, 102, 52, 93, 38,
    70, 0, 65, 42, 48, 11, 96, 46, 45, 47, 13, 56, 73, 17, 57, 25, 108, 54, 74, 117, 53, 51,
    118, 98, 105, 116, 18, 69, 59, 24, 28, 85, 29, 8, 80, 115, 113, 9, 49, 6, 27, 2, 104, 22,
    10, 1, 32, 55, 100, 5, 82, 95, 103, 16, 60, 114, 66, 67, 12, 64, 68, 79, 83, 43, 89, 36,
    86, 109, 75, 106, 31, 58, 84, 33, 14, 107, 62, 20, 44, 15, 72, 63, 92, 78, 37, 110, 94, 99,
    112, 21, 40, 101, 35, 97, 91, 77, 61,
)


def main():
    parser = parquet_parser(__doc__)
    parser.add_argument("--labels", choices=("dataset", "wesleyacheng"), default="dataset")
    args = parser.parse_args()
    maps = {"label": MODEL_CLASS_IDS} if args.labels == "wesleyacheng" else {}
    convert_parquet(args, class_maps=maps)


if __name__ == "__main__":
    main()
