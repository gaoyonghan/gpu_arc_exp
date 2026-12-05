def prepare_pixels(processor, images):
    return processor(images=images, return_tensors="pt")
