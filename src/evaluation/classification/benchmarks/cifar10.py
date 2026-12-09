"""Read the CIFAR-10 Python release batches and optionally export the labelled images."""

import argparse
import hashlib
import pickle
from pathlib import Path

from PIL import Image

from ..ground_truth import write_gt


# Only deserialize the six known CIFAR-10 release batches.
RELEASE_DIGESTS = {
    "f53d8d457504f7cff4ea9e021afcf0e0ad8e24a91f3fc42091b8adef61157831",
    "54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd",
    "766b2cef9fbc745cf056b3152224f7cf77163b330ea9a15f9392beb8b89bc5a8",
    "0f00d98ebfb30b3ec0ad19f9756dc2630b89003e10525f5e148445e82aa6a1f9",
    "3f7bb240661948b8f4d53e36ec720d8306f5668bd0071dcb4e6c947f78e9682b",
    "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
}


def targets(paths, image_dir):
    for path in paths:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() not in RELEASE_DIGESTS:
            raise ValueError(f'{path} is not a published CIFAR-10 Python batch')
        batch = pickle.loads(payload, encoding='bytes')
        if image_dir:
            (image_dir / path.name).mkdir(parents=True, exist_ok=True)
        for index, label in enumerate(batch[b'labels']):
            image_id = f'{path.name}/{index:05d}'
            if image_dir:
                rgb = batch[b'data'][index].reshape(3, 32, 32).transpose(1, 2, 0)
                Image.fromarray(rgb).save(image_dir / (image_id + '.png'))
            yield image_id, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', nargs='+', type=Path, required=True)
    parser.add_argument('--export-images', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_gt(targets(args.batches, args.export_images), args.output)


if __name__ == '__main__':
    main()
