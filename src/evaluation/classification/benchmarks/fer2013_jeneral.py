"""Convert the Jeneral/fer-2013 train.pt or test.pt release."""

import argparse
import pickle
from pathlib import Path

from ..ground_truth import write_gt


CLASSES = ('angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise')


class RecordsReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError('Expected plain image bytes and labels in the FER split')


def targets(split, image_dir):
    with split.open('rb') as stream:
        records = RecordsReader(stream).load()
    if image_dir:
        (image_dir / split.stem).mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(records):
        image_id = f'{split.stem}/{index}'
        if image_dir:
            (image_dir / (image_id + '.jpg')).write_bytes(row['img_bytes'])
        yield image_id, CLASSES.index(row['labels'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-file', type=Path, required=True)
    parser.add_argument('--export-images', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_gt(targets(args.split_file, args.export_images), args.output)


if __name__ == '__main__':
    main()
