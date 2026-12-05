"""Convert FairFace validation attributes to the selected output labels."""

from ..ground_truth import convert_parquet, parquet_parser


CLIP_LABELS = {'age': (0, 3, 1, 2, 4, 5, 6, 7, 8), 'gender': (1, 0), 'race': (1, 2, 0, 6, 4, 3, 5)}
AGE_GROUPS = (1, 1, 1, 1, 0, 0, 0, 2, 2)


def main():
    parser = parquet_parser(__doc__)
    parser.add_argument('--labels', choices=('race', 'age_groups', 'attributes'), required=True)
    args = parser.parse_args()
    if args.labels == 'race':
        labels = {'race': CLIP_LABELS['race']}
    elif args.labels == 'age_groups':
        labels = {'age': AGE_GROUPS}
    else:
        labels = CLIP_LABELS
    convert_parquet(args, columns=tuple(labels), class_maps=labels)


if __name__ == "__main__":
    main()
