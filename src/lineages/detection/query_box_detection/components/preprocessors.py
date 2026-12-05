def prepare_pixels(processor, images, remove_pixel_mask=False):
    inputs = processor(images=images, return_tensors="pt")
    if remove_pixel_mask:
        inputs.pop("pixel_mask", None)
    return inputs
