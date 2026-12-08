from types import SimpleNamespace


def forward(model, inputs, *, input_field=None):
    if input_field:
        return model(**{input_field: inputs[input_field]})
    return model(**inputs)


def forward_dpt(model, inputs):
    pixels = inputs["pixel_values"]
    outputs = model.dpt(pixels, output_hidden_states=True, return_dict=True)
    hidden_states = [
        feature
        for index, feature in enumerate(outputs.hidden_states[1:])
        if index in model.config.backbone_out_indices
    ]
    patch_size = model.config.patch_size
    features = model.neck(
        hidden_states=hidden_states,
        patch_height=pixels.shape[-2] // patch_size,
        patch_width=pixels.shape[-1] // patch_size,
    )
    return SimpleNamespace(logits=model.head(features))
