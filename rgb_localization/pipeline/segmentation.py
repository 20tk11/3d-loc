"""Use the original segmentation inference functions without changing preprocessing."""
import sys
from pathlib import Path

def load_configured_model(checkpoint, device):
    import torch
    from infer_location import BASE_CKPT, load_model
    from transformers import SegformerConfig, SegformerForSemanticSegmentation

    try:
        config = SegformerConfig.from_pretrained(BASE_CKPT, local_files_only=True)
    except OSError:
        return load_model(checkpoint, device)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    classes = weights["decode_head.classifier.weight"].shape[0]
    config.num_labels = classes
    model = SegformerForSemanticSegmentation(config)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval(), classes


def segment(source, destination, checkpoint, segment_dir, full_size=False):
    sys.path.insert(0, str(segment_dir))
    try:
        from infer_location import LocationImages, save_prediction, IMAGE_SIZE
        import torch
        import numpy as np
        import torch.nn.functional as F
        from torch.utils.data import DataLoader
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model, num_classes = load_configured_model(checkpoint, device)
        loader = DataLoader(LocationImages([source], IMAGE_SIZE), batch_size=8,
                            shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))
        with torch.inference_mode():
            for images, idxs in loader:
                logits = model(pixel_values=images.to(device)).logits
                logits = F.interpolate(logits, size=(IMAGE_SIZE, IMAGE_SIZE),
                                       mode='bilinear', align_corners=False)
                preds = logits.argmax(dim=1).cpu().numpy().astype(np.uint8)
                for pred in preds:
                    save_prediction(pred, source, destination, 'color', full_size)
        return {'file': str(destination), 'checkpoint': str(checkpoint), 'device': str(device),
                'num_classes': num_classes, 'image_size': IMAGE_SIZE, 'full_size': full_size}
    finally:
        sys.path.remove(str(segment_dir))
