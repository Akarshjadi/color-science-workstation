"""Preview renderer: contact sheets, side-by-side comparisons."""
import numpy as np
import cv2
from PIL import Image
from pathlib import Path
from typing import Optional

def make_contact_sheet(images: dict[str, np.ndarray], 
                        out_path: str,
                        cols: int = 3,
                        target_size: tuple = (384, 216)) -> None:
    """Create labeled contact sheet from dict of name->image.
    
    images: dict mapping label -> (H, W, 3) uint8 or float [0,1] array.
    """
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    
    # Normalize all to uint8
    normalized = {}
    for name, img in images.items():
        if img.dtype == np.float64 or img.dtype == np.float32:
            img = np.clip(img, 0.0, 1.0)
            img = (img * 255).astype(np.uint8)
        normalized[name] = img
    
    # Resize to uniform size
    resized = {}
    for name, img in normalized.items():
        h, w = img.shape[:2]
        new_w, new_h = target_size
        resized[name] = cv2.resize(img, (new_w, new_h))
    
    # Build grid
    names = list(resized.keys())
    n = len(names)
    rows = (n + cols - 1) // cols
    
    cell_w, cell_h_img = target_size
    label_h = 20
    cell_h = cell_h_img + label_h
    
    sheet = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
    sheet[:] = 30  # dark background
    
    for idx, name in enumerate(names):
        r = idx // cols
        c = idx % cols
        y0 = r * cell_h
        x0 = c * cell_w
        
        sheet[y0+label_h:y0+label_h+cell_h_img, x0:x0+cell_w] = resized[name]
        # Add label
        cv2.putText(sheet, name, (x0+4, y0+14), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    
    cv2.imwrite(out_path, sheet)

def make_side_by_side(img_a: np.ndarray, img_b: np.ndarray, 
                       label_a: str, label_b: str, out_path: str) -> None:
    """Side-by-side comparison."""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    
    def _norm(img):
        if img.dtype == np.float64 or img.dtype == np.float32:
            img = np.clip(img, 0.0, 1.0)
            return (img * 255).astype(np.uint8)
        return img
    
    a = _norm(img_a)
    b = _norm(img_b)
    
    # Resize to same height
    h = min(a.shape[0], b.shape[0])
    a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
    b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
    
    combined = np.hstack([a, b])
    cv2.putText(combined, label_a, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.putText(combined, label_b, (a.shape[1]+10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
    cv2.imwrite(out_path, combined)
