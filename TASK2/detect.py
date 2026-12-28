"""Image detection at two sizes, merged. One size alone misses some animals:
the larger one finds more of them in group photos, the normal one (used in training)
is more reliable on close-ups."""
import torch
from torchvision.ops import nms

SIZES = (640, 960)


def detect(model, frame, conf=0.25):
    """Returns [(name, confidence, (x1, y1, x2, y2)), ...]. One box per animal."""
    boxes = torch.cat([model(frame, conf=conf, imgsz=size, verbose=False)[0].boxes.data.cpu()
                       for size in SIZES])
    # Where the two passes (or two names) overlap, keep only the most confident box.
    keep = nms(boxes[:, :4], boxes[:, 4], 0.65)    # animals in groups overlap a lot
    found = []
    for x1, y1, x2, y2, p, c in boxes[keep].tolist():       # most confident first
        area = (x2 - x1) * (y2 - y1)
        # A weak box lying almost wholly inside a surer one is a second reading of that animal.
        inside = any(max(0, min(x2, b[2]) - max(x1, b[0])) * max(0, min(y2, b[3]) - max(y1, b[1]))
                     > 0.8 * area for _, _, b in found)
        if not (p < 0.5 and inside):
            found.append((model.names[int(c)], p, (int(x1), int(y1), int(x2), int(y2))))
    return found
