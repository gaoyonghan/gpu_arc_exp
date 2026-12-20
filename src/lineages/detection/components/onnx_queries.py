from pathlib import Path

import numpy as np

from .registry import apply_steps, bind_operation, bind_slots, configured_steps


class OnnxDetrBoxes:
    @classmethod
    def from_record(cls, record, model_path, backend):
        session = backend.open_session(Path(model_path) / record['options']['weight'])
        return cls(record, session)

    def __init__(self, record, session):
        self.session = session
        self.run = bind_operation('forward', record['forward'], inputs=('session', 'feeds'))
        self.image_steps = configured_steps('preprocess', record['preprocess'])
        self.fixed_inputs = {name: bind_operation('preprocess', spec)()
                             for name, spec in record['fixed_inputs'].items()}
        self.stack = bind_operation('preprocess', record['batch'], inputs=('frames',))
        self.decode_config = record['postprocess']
        self.score_steps = configured_steps('postprocess', self.decode_config['score_steps'])
        self.select = bind_operation('postprocess', self.decode_config['select'], inputs=('scores',))
        self.post = bind_slots('postprocess', self.decode_config['operations'], {
            'scores': (1, ()), 'boxes': (1, ()), 'convert': (1, ()),
            'filter': (2, ()), 'restore': (2, ()), 'format': (3, ()),
        })

    def prepare(self, images):
        image, = images  # This exported graph has a fixed batch dimension of one.
        pixels = self.stack([apply_steps(image, self.image_steps)])
        return {'pixel_values': pixels, **self.fixed_inputs}, (image.height, image.width)

    def forward(self, inputs):
        return self.run(self.session, inputs)

    def decode(self, outputs, hw, threshold):
        logits = self.post['scores'](outputs)[0]
        boxes = self.post['boxes'](outputs)[0]
        scores, labels = self.select(apply_steps(logits, self.score_steps))
        order = np.argsort(-scores, kind='stable')
        keep = order[self.post['filter'](scores[order], threshold)]
        corners = self.post['convert'](boxes[keep].astype(np.float64))
        return [self.post['format'](self.post['restore'](corners, hw).tolist(), scores[keep], labels[keep])]
