# NO IMPORTS

def build_model(torch, nn, models, classes):
    ckpt = torch.load("resnex101.pt", map_location="cpu")
    classes = [str(c) for c in ckpt["classes"]]

    model = models.resnext101_32x8d(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    model.load_state_dict(ckpt["model"])
    model.eval()

    return model, classes


def predict(model, image, preprocess, torch):
    if image.mode != "RGB":
        image = image.convert("RGB")

    x = preprocess(image).unsqueeze(0)

    with torch.inference_mode():
        logits = model(x)
        return int(logits.argmax(1).item()) 