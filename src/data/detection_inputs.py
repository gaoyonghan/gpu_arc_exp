import json
from contextlib import ExitStack
from pathlib import Path
import warnings
from zipfile import ZipFile

from PIL import Image, ImageFile

from .image_folder import list_images


class DetectionInputs:
    """Image-only inputs. A manifest retains exact names for archive and file sources."""

    def __init__(self, config, stack):
        self.stack = stack
        self.archives = {}
        self.allow_truncated = config.get("allow_truncated_images", False)
        if 'image_manifest' in config and 'image_dir' in config:
            raise ValueError('Choose one image_dir or image_manifest')
        if 'image_manifest' in config:
            with Path(config['image_manifest']).open() as rows:
                self.records = [json.loads(row) for row in rows]
        else:
            root = Path(config['image_dir'])
            self.records = [{'file_name': path.relative_to(root).as_posix(), 'path': str(path)}
                            for path in list_images(root, config.get('recursive', False))]
        if len({r['file_name'] for r in self.records}) != len(self.records):
            raise ValueError('Duplicate image identifier in input')

    def load(self, record):
        try:
            return self._read(record)
        except OSError as exc:
            if not self.allow_truncated or 'truncated' not in str(exc):
                raise
            warnings.warn(f"Retrying truncated image {record['file_name']}: {exc}", stacklevel=2)
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            return self._read(record)
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous

    def _read(self, record):
        with ExitStack() as stack:
            if 'archive' in record:
                filename = record['archive']
                if filename not in self.archives:
                    self.archives[filename] = self.stack.enter_context(ZipFile(filename))
                source = stack.enter_context(self.archives[filename].open(record['member']))
            else:
                source = record['path']
            return stack.enter_context(Image.open(source)).convert('RGB')
