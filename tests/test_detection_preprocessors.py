import unittest
import numpy as np
from src.lineages.detection.components import preprocessors as p


class GeometryTests(unittest.TestCase):
    def test_limit_rounding_and_yolos_grid(self):
        self.assertEqual(
            p.resize_hw((211, 1781), shortest_edge=800, longest_edge=1333), (158, 1333)
        )
        self.assertEqual(
            p.resize_hw(
                (1781, 211),
                shortest_edge=800,
                longest_edge=1333,
                divisor=16,
                portrait_uses_raw_size=True,
            ),
            (1328, 144),
        )

    def test_non_square_padding_and_mask(self):
        pixels = np.arange(21, dtype=np.float32).reshape(1, 3, 7)
        padded, borders = p.pad(pixels, (6, 10), center=True, value=-11)
        self.assertEqual(borders, (1, 1, 2, 2))
        mask = p.valid_mask((6, 10), borders)
        np.testing.assert_array_equal(padded[0][mask.astype(bool)], pixels.ravel())
        np.testing.assert_equal(padded[0][mask == 0], -11)

    def test_batch_padding_without_a_model_mask(self):
        wide = np.ones((3, 2, 4), dtype=np.float32)
        tall = np.full((3, 3, 2), 2, dtype=np.float32)
        batch = p.batch_pixels([wide, tall], [], pixel_mask=False, pad_batch=True)
        self.assertEqual(set(batch), {"pixel_values"})
        values = batch["pixel_values"].numpy()
        self.assertEqual(values.shape, (2, 3, 3, 4))
        np.testing.assert_array_equal(values[0, :, :2], wide)
        np.testing.assert_array_equal(values[1, :, :, :2], tall)
        np.testing.assert_equal(values[0, :, 2], 0)
        np.testing.assert_equal(values[1, :, :, 2:], 0)

    def test_letterbox_inverse_uses_native_half_padding(self):
        image = np.full((3, 8, 3), 17, np.uint8)
        out, g = p.letterbox(image, (8, 8))
        self.assertEqual(g.pad_ltrb, (0, 2, 0, 3))
        self.assertEqual(g.ratio_pad, ((1, 1), (0, 2.5)))
        self.assertEqual(out[2, 0].tolist(), [17] * 3)
        self.assertEqual(out[1, 0].tolist(), [114] * 3)

    def test_camera_uses_real_axes_and_padding(self):
        K = p.camera_input((20, 40))
        transformed = p.camera_affine(K, gain_xy=(2, 3), offset_xy=(1, 5))
        np.testing.assert_allclose(transformed, [[80, 0, 41], [0, 120, 35], [0, 0, 1]])
        self.assertEqual(K[0, 2], 20)

    def test_caption_spans_and_separate_tasks(self):
        cats = [dict(name="Red_(FOX)"), dict(name="Dog")]
        text, spans = p.OPERATIONS["caption_spans"](cats)
        self.assertEqual(
            [[text[l:r] for l, r in span] for span in spans], [["red", "fox"], ["dog"]]
        )
        self.assertEqual(
            p.task_and_classes(cats, 2),
            (["Detect red fox, dog."] * 2, ["red fox", "dog"] * 2, [2, 2]),
        )

    def test_owl_tensor_geometry_matches_v1(self):
        import torch
        import torch.nn.functional as F

        rng = np.random.default_rng(42)
        raw = rng.integers(0, 256, (17, 53, 3), dtype=np.uint8)
        values = p.rescale(torch.as_tensor(p.layout(raw)).float(), None, divisor=255)
        hw = p.resize_hw(raw.shape[:2], canvas=(24, 24), use_inverse_ratio=True)
        fitted = p.resize(values, hw, backend="torch")
        actual, _ = p.pad(fitted, (24, 24))
        self.assertEqual(hw, (7, 24))
        source = torch.from_numpy(raw).permute(2, 0, 1).float() / 255
        expected = torch.zeros(3, 24, 24)
        expected[:, :7] = F.interpolate(source[None], (7, 24), mode="bilinear",
                                         align_corners=False, antialias=False)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fused_torch_pixel_normalization(self):
        import torch

        raw = torch.arange(12, dtype=torch.uint8).reshape(3, 2, 2)
        actual = p.normalize(
            raw, [0.5, 0.4, 0.3], [0.2, 0.3, 0.4], axis=0, fused_factor=1 / 255
        )
        expected = (
            raw.float() - torch.tensor([0.5, 0.4, 0.3])[:, None, None] * 255
        ) / (torch.tensor([0.2, 0.3, 0.4])[:, None, None] * 255)
        torch.testing.assert_close(actual, expected)

    def test_rect_group_and_auto_shape_are_distinct(self):
        self.assertEqual(p.rect_batch_hw([(320, 640), (100, 400)], 640, 32), (352, 672))
        self.assertEqual(
            p.autoshape_batch_hw([(320, 640), (100, 400)], 640, 32), (320, 640)
        )


if __name__ == "__main__":
    unittest.main()
