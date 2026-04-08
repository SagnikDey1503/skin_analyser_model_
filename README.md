# Face Analysis Model

Multi-task face analysis built on a frozen DINOv2 ViT-L/14 backbone with three task-specific heads: classification, wrinkle segmentation, and acne detection. Given a face image, the model produces severity scores (1-5) for eight skin features, a pixel-level wrinkle mask, and a patch-level acne objectness map.

## Requirements

```
torch>=2.1.0
torchvision>=0.16.0
pillow>=10.0.0
```

The DINOv2 backbone is downloaded automatically via `torch.hub` on first use (requires internet access).

## Checkpoints

| File | Contents |
|------|----------|
| `checkpoints/face_analyzer_full.pt` | All three heads (cls, wrinkle, acne) in a single file |
| `checkpoints/best_cls.pt` | Classification head only |
| `checkpoints/best_wrinkle.pt` | Wrinkle segmentation head only |
| `checkpoints/best_acne.pt` | Acne detection head only |

The full checkpoint is a dict with keys `"cls"`, `"wrinkle"`, and `"acne"`, each containing the respective head's `state_dict`. The per-head checkpoints are plain `state_dict` files.

Note: checkpoints do **not** include the backbone weights. The frozen DINOv2 backbone is loaded from `torch.hub` at model init time.

## Loading the Full Checkpoint

```python
import torch
from models.face_analyzer import FaceAnalyzer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = FaceAnalyzer(n_isgd_labels=7).to(device)

state = torch.load("checkpoints/face_analyzer_full.pt", map_location=device, weights_only=True)
model.cls_head.load_state_dict(state["cls"])
model.wrinkle_head.load_state_dict(state["wrinkle"])
model.acne_head.load_state_dict(state["acne"])
model.eval()
```

## Loading Individual Head Checkpoints

Useful when you only need a subset of tasks:

```python
# Classification head only
model.cls_head.load_state_dict(
    torch.load("checkpoints/best_cls.pt", map_location=device, weights_only=True)
)

# Wrinkle head only
model.wrinkle_head.load_state_dict(
    torch.load("checkpoints/best_wrinkle.pt", map_location=device, weights_only=True)
)

# Acne head only
model.acne_head.load_state_dict(
    torch.load("checkpoints/best_acne.pt", map_location=device, weights_only=True)
)
```

## Input Format

Images must be RGB, resized to 224x224, and normalized with ImageNet statistics:

```python
from torchvision import transforms
from PIL import Image

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

img = Image.open("face.jpg").convert("RGB")
tensor = preprocess(img).unsqueeze(0).to(device)  # (1, 3, 224, 224)
```

## Running Inference

### Full Analysis (All Tasks)

```python
with torch.no_grad():
    results = model.predict_all(tensor)
```

`predict_all` returns a dict with the following keys:

| Key | Shape | Range | Description |
|-----|-------|-------|-------------|
| `active_acne` | `(B,)` | 1.0 - 5.0 | Acne severity score |
| `acne_scars` | `(B,)` | 2.5 | Placeholder (not yet trained) |
| `skin_quality` | `(B,)` | 1.0 - 5.0 | Derived from oily/clear skin scores |
| `pigmentation` | `(B,)` | 1.0 - 5.0 | Placeholder (not yet trained) |
| `wrinkles` | `(B,)` | 1.0 - 5.0 | Average of classification and segmentation severity |
| `sagging_volume` | `(B,)` | 1.0 - 5.0 | Derived from chubby/double-chin scores |
| `under_eye` | `(B,)` | 1.0 - 5.0 | Dark circles severity |
| `hair_health` | `(B,)` | 1.0 - 5.0 | Receding hairline severity |
| `wrinkle_mask` | `(B, 1, 224, 224)` | 0.0 - 1.0 | Pixel-level wrinkle probability map |
| `acne_objectness` | `(B, 16, 16)` | 0.0 - 1.0 | Patch-level acne presence probability |

### Individual Heads

For more control, extract backbone features once and run specific heads:

```python
with torch.no_grad():
    patches = model.extract(tensor)          # (B, 256, 1024)

    # Classification: 7 binary logits (or severity scores)
    logits = model.forward_cls(patches)      # (B, 7)
    severity = model.cls_head.severity(patches)  # (B, 7) in [1, 5]

    # Wrinkle segmentation
    mask, patch_pred = model.forward_wrinkle(patches)
    # mask: (B, 1, 224, 224) logits -- apply sigmoid for probabilities
    # patch_pred: (B, 16, 16) patch-level logits

    # Acne detection
    obj, sev = model.forward_acne(patches)
    # obj: (B, 16, 16) objectness logits -- apply sigmoid for probabilities
    # sev: (B, 1) severity in [1, 5]
```

### Classification Label Mapping

The classification head produces 7 outputs corresponding to ISGD attributes:

| Index | Attribute |
|-------|-----------|
| 0 | dark_circles |
| 1 | wrinkle |
| 2 | receding_hairline |
| 3 | oily_skin |
| 4 | clear_skin |
| 5 | chubby |
| 6 | double_chin |

## Using Features for Downstream Tasks

### Extracting Backbone Features

The frozen DINOv2 backbone produces 256 patch tokens of dimension 1024. These can be used directly as input features for custom downstream heads:

```python
with torch.no_grad():
    features = model.extract(tensor)  # (B, 256, 1024)
```

### Replacing or Adding Heads

To add a custom head for a new task, operate on the extracted patch features:

```python
import torch.nn as nn

class CustomHead(nn.Module):
    def __init__(self, dim=1024, n_classes=10):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, patches):
        # patches: (B, 256, 1024)
        pooled = self.pool(patches.transpose(1, 2)).squeeze(-1)  # (B, 1024)
        return self.fc(pooled)

custom_head = CustomHead(n_classes=5).to(device)

# Use frozen backbone features as input
with torch.no_grad():
    features = model.extract(tensor)
logits = custom_head(features)
```

When fine-tuning only the new head, the backbone remains frozen by default -- no need to freeze it manually.

### Using the Wrinkle Mask

The wrinkle segmentation output is a full-resolution probability map:

```python
with torch.no_grad():
    results = model.predict_all(tensor)

mask = results["wrinkle_mask"][0, 0].cpu().numpy()  # (224, 224) in [0, 1]

# Threshold for binary mask
binary_mask = (mask > 0.5).astype("uint8")

# Compute coverage ratio
coverage = mask.mean()
```

### Using the Acne Objectness Map

The acne head outputs a 16x16 grid where each cell covers a 14x14 pixel patch:

```python
acne_map = results["acne_objectness"][0].cpu().numpy()  # (16, 16) in [0, 1]

# Find patches with detected acne
acne_patches = (acne_map > 0.5)

# Upscale to image resolution for visualization
import torch.nn.functional as F
acne_heatmap = F.interpolate(
    results["acne_objectness"].unsqueeze(1),  # (B, 1, 16, 16)
    size=(224, 224), mode="bilinear", align_corners=False,
)
```

## Architecture Overview

```
Input Image (B, 3, 224, 224)
        |
  DINOv2 ViT-L/14 (frozen)
        |
  Patch Tokens (B, 256, 1024)
        |
   +---------+-----------+
   |         |           |
 cls_head  wrinkle_head  acne_head
   |         |           |
 7 logits  mask+patches  obj+severity
```
