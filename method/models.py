def logits(extractor_model, images):
    import torch
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    output = extractor_model((images - mean) / std)
    if output.ndim != 2 or output.shape[1] != 48:
        raise RuntimeError("Extractor is not the registered 48-bit model")
    return output
