def encode_model(pipeline, model):
    """Encode a PyTorch network one Theta window at a time."""
    return pipeline.encode(model, batch_size=1)
