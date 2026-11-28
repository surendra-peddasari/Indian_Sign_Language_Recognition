
"""Inference code for the sign recognizer: EfficientNet-B0 (main) plus a hand-keypoint SVM (second opinion)."""
from pathlib import Path
import joblib, numpy as np, torch
from torch import nn
from torchvision import models
from torchvision.transforms import v2
from PIL import Image, ImageOps
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

CLASSES = list("ABCDEFGHIKLMNOPQRSTUVWXY")          # alphabetical order = order used in training
ATTEMPTS = [(0.3, 1), (0.3, 2), (0.1, 2), (0.1, 3)]   # (confidence, canvas scale), as in keypoint extraction


class SignRecognizer:
    def __init__(self, outputs_dir):
        out = Path(outputs_dir)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        eff = models.efficientnet_b0(weights=None)
        eff.classifier[1] = nn.Linear(eff.classifier[1].in_features, len(CLASSES))
        eff.load_state_dict(torch.load(out / "effnet_b0.pt", map_location=self.dev))
        self.eff = eff.to(self.dev).eval()
        self.tf = v2.Compose([v2.Resize((224, 224), antialias=True), v2.ToDtype(torch.float32, scale=True),
                              v2.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        self.kmodel = joblib.load(out / "keypoint_model.joblib")["model"]
        model_path = str(out / "hand_landmarker.task")
        def make(conf):
            return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.IMAGE, num_hands=2,
                min_hand_detection_confidence=conf, min_hand_presence_confidence=conf, min_tracking_confidence=conf))
        self.lm = {0.3: make(0.3), 0.1: make(0.1)}

    def _effnet(self, im):
        small = np.asarray(im.resize((256, 256), Image.LANCZOS))          # whole image squashed, nothing cropped
        x = self.tf(torch.from_numpy(small).permute(2, 0, 1)).unsqueeze(0).to(self.dev)
        with torch.no_grad(), torch.autocast("cuda", enabled=self.dev.type == "cuda"):
            p = torch.softmax(self.eff(x).float(), 1)[0].cpu().numpy()
        order = np.argsort(-p)[:5]
        return [(CLASSES[i], float(p[i])) for i in order]

    def _keypoints(self, im):
        s = 640 / max(im.size)
        if s < 1:
            im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
        rgb = np.ascontiguousarray(np.asarray(im))
        h, w = rgb.shape[:2]
        for attempt, (conf, k) in enumerate(ATTEMPTS, start=1):
            img = rgb
            if k > 1:
                img = np.full((h * k, w * k, 3), 124, np.uint8)
                y0, x0 = (h * k - h) // 2, (w * k - w) // 2
                img[y0:y0 + h, x0:x0 + w] = rgb
            r = self.lm[conf].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
            if r.hand_world_landmarks:
                best = int(np.argmax([hd[0].score for hd in r.handedness]))
                wl = np.array([(q.x, q.y, q.z) for q in r.hand_world_landmarks[best]], np.float32)
                img_pts = np.array([(q.x, q.y) for q in r.hand_landmarks[best]], np.float32)
                img_pts = (k * img_pts - (k - 1) / 2) * np.array([w, h], np.float32)   # back to original pixels
                P = wl - wl[0]
                P = P / max(float(np.linalg.norm(P[9])), 1e-6)
                letter = CLASSES[int(self.kmodel.predict(P[1:].reshape(1, -1))[0])]
                return letter, attempt, img_pts, (w, h)
        return None, 0, None, (w, h)

    def predict(self, image):
        """image: a PIL image. Returns EfficientNet top-5, keypoint prediction, the attempt that found the hand."""
        im = ImageOps.exif_transpose(image).convert("RGB")                # apply the phone's rotation tag
        top5 = self._effnet(im)
        kp, attempt, pts, size = self._keypoints(im)
        return {"top5": top5, "keypoint": kp, "keypoint_attempt": attempt, "keypoints_xy": pts, "keypoints_size": size}
