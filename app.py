from flask import Flask, request, render_template, redirect, url_for, flash, session, send_from_directory, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import os, re, sqlite3, torch, warnings, cv2
from typing import Optional, cast, Any, Dict
import numpy as np
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn
import pytesseract
import PyPDF2
from pdf2image import convert_from_path
from transformers import (
    BartTokenizer, BartForConditionalGeneration,
    AutoTokenizer, AutoModelForSeq2SeqLM,
    CLIPProcessor, CLIPModel,
    PreTrainedTokenizerBase, PreTrainedModel
)
from sklearn.covariance import LedoitWolf

warnings.filterwarnings('ignore')

# ================= FLASK APP ==========================
app = Flask(__name__)
app.secret_key = "medvision_secret_key"

# ================= DATABASE ==========================
DATABASE = "users.db"

def init_db():
    with sqlite3.connect(DATABASE) as conn:
        conn.cursor().execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        """)
        conn.commit()

init_db()

# ================= CONFIGURATION =====================
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ================= DISEASE CONFIG ====================
DISEASES = ['Normal', 'Effusion', 'Opacity', 'Cardiomegaly', 'Edema', 'Pneumothorax']
NUM_CLASSES = len(DISEASES)
PER_CLASS_THRESHOLDS = [0.5] * NUM_CLASSES

DISEASE_COL_TO_IDX = {
    'Effusion': 1, 'Opacity': 2, 'Cardiomegaly': 3, 'Edema': 4, 'Pneumothorax': 5,
}

LANGUAGE_CODE_MAP = {
    'en':      'english',
    'te':      'telugu',
    'hi':      'hindi',
    'english': 'english',
    'telugu':  'telugu',
    'hindi':   'hindi',
}

LANGUAGE_DISPLAY = {
    'english': 'English',
    'telugu':  'Telugu (తెలుగు)',
    'hindi':   'Hindi (हिंदी)',
}

# ================= MODEL DEFINITION ==================
try:
    import torchxrayvision as xrv
    TXV_AVAILABLE = True
    print("TorchXRayVision available")
except ImportError:
    TXV_AVAILABLE = False
    print("TorchXRayVision not available — using ImageNet init")

class XRayDenseNet(nn.Module):
    def __init__(self, num_classes, dropout=0.5):
        super().__init__()
        self.use_txv = TXV_AVAILABLE
        if TXV_AVAILABLE:
            txv_model = xrv.models.DenseNet(weights='densenet121-res224-all')
            self.features = txv_model.features
            self.rgb_to_gray = nn.Conv2d(3, 1, kernel_size=1, bias=False)
            with torch.no_grad():
                lum = torch.tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)
                self.rgb_to_gray.weight.copy_(lum)
            self.register_buffer('img_mean', torch.tensor([0.485,0.456,0.406]).view(1,3,1,1))
            self.register_buffer('img_std',  torch.tensor([0.229,0.224,0.225]).view(1,3,1,1))
        else:
            backbone = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
            self.features    = backbone.features
            self.rgb_to_gray = None

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(1024, 256), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(256, num_classes)
        )
        try:
            denseblock4  = getattr(self.features, 'denseblock4', None)
            denselayer16 = getattr(denseblock4, 'denselayer16', None) if denseblock4 is not None else None
            self.gradcam_layer = getattr(denselayer16, 'conv2', None) if denselayer16 is not None else None
            if self.gradcam_layer is None:
                raise AttributeError("GradCAM layer not found via getattr")
        except AttributeError:
            self.gradcam_layer = list(self.features.children())[-1]

    def forward(self, x):
        if self.use_txv and self.rgb_to_gray is not None:
            x = x * self.img_std + self.img_mean
            x = self.rgb_to_gray(x)
            x = (x - 0.5) * 2048.0
        feats  = self.features(x)
        pooled = self.pool(feats)
        return self.classifier(pooled)

# ================= LOAD MODELS =======================
MODEL_DIR = "xray_models_v5"

xray_model = XRayDenseNet(NUM_CLASSES).to(device)
xray_model.load_state_dict(
    torch.load(f"{MODEL_DIR}/densenet121_multilabel.pth",
               map_location=device, weights_only=True)
)
xray_model.eval()
print("XRayDenseNet loaded.")

meta_path = f"{MODEL_DIR}/metadata.pth"
if os.path.exists(meta_path):
    meta = torch.load(meta_path, map_location="cpu", weights_only=True)
    PER_CLASS_THRESHOLDS = [float(t) for t in meta["per_class_thresholds"]]
    print(f"Thresholds: {dict(zip(DISEASES, [f'{t:.2f}' for t in PER_CLASS_THRESHOLDS]))}")
else:
    print("WARNING: metadata.pth not found — using default threshold 0.5")

BART_PATH      = f"{MODEL_DIR}/bart_cxr_finetuned"
bart_tokenizer = BartTokenizer.from_pretrained(BART_PATH)

os.makedirs("offload_tmp", exist_ok=True)
try:
    bart_model: BartForConditionalGeneration = BartForConditionalGeneration.from_pretrained(
        BART_PATH,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    bart_model = bart_model.to(device)  # type: ignore[assignment]
    bart_model.eval()
    print("BART loaded.")
except Exception as e:
    print(f"BART FAILED TO LOAD: {e}")
    raise

# ================= CLIP GATEKEEPER ===================
print("Loading CLIP gatekeeper...")
_clip_model: CLIPModel = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
_clip_model = _clip_model.to(device)  # type: ignore[assignment]
_clip_proc  = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
_clip_model.eval()
CLIP_THRESHOLD = 0.75
CXR_LABELS = [
    "a chest X-ray radiograph",
    "a photograph, natural image, or non-medical image"
]
print(f"CLIP gatekeeper ready (threshold={CLIP_THRESHOLD})")


def is_chest_xray_clip(image: Image.Image) -> Dict[str, object]:
    proc: Any = _clip_proc
    inputs = proc(
        text=CXR_LABELS,
        images=image,
        return_tensors="pt",
        padding=True
    )
    inputs = inputs.to(device)
    with torch.no_grad():
        outputs = _clip_model(**inputs)
        logits = outputs.logits_per_image
        probs = logits.softmax(dim=1)[0]
    cxr_prob = float(probs[0])
    accepted = cxr_prob >= CLIP_THRESHOLD
    return {
        'passed': accepted,
        'confidence': round(cxr_prob * 100, 1),
        'note': f"CXR prob={cxr_prob:.3f} (threshold={CLIP_THRESHOLD})"
    }

# ================= MAHALANOBIS OOD ===================
class MahalanobisOOD:
    def __init__(self, model: nn.Module, device: torch.device):
        self.model     = model
        self.device    = device
        self.mean_: Optional[np.ndarray] = None
        self.cov_inv: Optional[np.ndarray] = None
        self.threshold: Optional[float] = None
        self._hook_out: Optional[torch.Tensor] = None
        self._hook = model.pool.register_forward_hook(self._capture)  # type: ignore[attr-defined]

    def _capture(self, module: Any, inp: Any, out: torch.Tensor) -> None:
        self._hook_out = out.detach().squeeze(-1).squeeze(-1)

    def _extract(self, tensor: torch.Tensor) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            self.model(tensor)
        if self._hook_out is None:
            raise RuntimeError("Forward hook did not capture output")
        return self._hook_out.cpu().numpy()[0]

    def fit(self, image_paths: list, val_paths: Optional[list] = None, percentile: float = 97.5) -> "MahalanobisOOD":
        print(f"Mahalanobis: fitting on {len(image_paths)} images...")
        feats = []
        for p in image_paths:
            try:
                img = Image.open(p).convert('RGB')
                t   = val_transform(img).unsqueeze(0).to(self.device)  # type: ignore[arg-type]
                feats.append(self._extract(t))
            except Exception:
                continue
        if len(feats) < 10:
            print("  Not enough images to fit Mahalanobis — detector disabled.")
            return self
        feats_arr = np.array(feats)
        cov   = LedoitWolf().fit(feats_arr)
        self.mean_   = cov.location_
        self.cov_inv = np.linalg.pinv(cov.covariance_)

        ref_feats = feats_arr if val_paths is None else self._extract_paths(val_paths)
        dists = [self._dist(f) for f in ref_feats]
        self.threshold = float(np.percentile(dists, percentile))
        print(f"  Threshold ({percentile}th pct) = {self.threshold:.2f}")
        return self

    def _extract_paths(self, paths: list) -> np.ndarray:
        out = []
        for p in paths:
            try:
                img = Image.open(p).convert('RGB')
                t   = val_transform(img).unsqueeze(0).to(self.device)  # type: ignore[arg-type]
                out.append(self._extract(t))
            except Exception:
                continue
        return np.array(out)

    def _dist(self, feat: np.ndarray) -> float:
        if self.mean_ is None or self.cov_inv is None:
            raise ValueError("Mahalanobis not fitted")
        mean_   = cast(np.ndarray, self.mean_)
        cov_inv = cast(np.ndarray, self.cov_inv)
        diff = feat - mean_
        return float(np.sqrt(np.clip(diff @ cov_inv @ diff, 0, None)))

    def check(self, tensor: torch.Tensor) -> dict:
        if self.threshold is None:
            return {'passed': True, 'distance': 0.0, 'note': 'detector not fitted'}
        dist = self._dist(self._extract(tensor))
        passed = dist <= self.threshold
        return {
            'passed':    passed,
            'distance':  round(dist, 2),
            'threshold': round(self.threshold, 2),
            'note':      f"dist={dist:.2f} (threshold={self.threshold:.2f})"
        }

    def remove_hook(self) -> None:
        self._hook.remove()


_mahal_ood: Optional[MahalanobisOOD] = None

def _try_fit_mahalanobis() -> None:
    global _mahal_ood
    train_paths_file = os.path.join(MODEL_DIR, "train_image_paths.txt")
    if not os.path.exists(train_paths_file):
        print("Mahalanobis: train_image_paths.txt not found — skipping fit.")
        return

    with open(train_paths_file) as f:
        paths = [l.strip() for l in f if l.strip() and os.path.exists(l.strip())]

    if len(paths) < 20:
        print(f"Mahalanobis: only {len(paths)} valid paths found — skipping fit.")
        return

    _mahal_ood = MahalanobisOOD(xray_model, device)
    _mahal_ood.fit(paths[:500])

_try_fit_mahalanobis()

# ================= GRAD-CAM ==========================
class GradCAM:
    def __init__(self, model: XRayDenseNet):
        self.model       = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients:   Optional[torch.Tensor] = None
        self._hooks: list = []
        target = model.gradcam_layer
        assert target is not None, "GradCAM target layer must not be None"
        self._hooks.append(target.register_forward_hook(self._fwd))
        self._hooks.append(target.register_full_backward_hook(self._bwd))  # type: ignore[arg-type]

    def _fwd(self, m: Any, inp: Any, out: torch.Tensor) -> None:
        self.activations = out.detach()

    def _bwd(self, m: Any, gi: Any, go: Any) -> None:
        # go is typed as _grad_t by PyTorch stubs but arrives as a tuple at runtime
        self.gradients = go[0].detach()

    def generate(self, tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.zero_grad()
        logits = self.model(tensor)
        logits[0, class_idx].backward()

        if self.gradients is None or self.activations is None:
            return np.zeros((224, 224))

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam = (weights * self.activations).sum(dim=1).squeeze()
        cam = torch.relu(cam).cpu().numpy()
        cam = cv2.resize(cam, (224, 224))
        if cam.max() > 0:
            cam /= cam.max()
        return cam

    def generate_merged(self, tensor: torch.Tensor, class_indices: list) -> np.ndarray:
        maps = [self.generate(tensor, i) for i in class_indices]
        return np.max(np.stack(maps), axis=0) if maps else np.zeros((224, 224))

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()

_gradcam = GradCAM(xray_model)

# ================= TRANSFORMS ========================
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ================= UTILITIES =========================

# FIX 1: Expanded keyword lists to catch real-world radiology report phrasing.
# Each disease now has broader synonyms and partial-match terms.
DISEASE_KEYWORDS = {
    'Normal': [
        'normal', 'no acute', 'unremarkable', 'clear lungs', 'no abnormality',
        'within normal limits', 'no significant', 'no active disease',
        'no acute cardiopulmonary', 'lungs are clear', 'no focal',
    ],
    'Effusion': [
        'effusion', 'pleural fluid', 'pleural collection', 'hydrothorax',
        'blunting', 'costophrenic', 'bilateral pleural', 'layering fluid',
        'subpulmonic', 'parapneumonic', 'exudate', 'transudate',
    ],
    'Opacity': [
        'opacity', 'consolidation', 'infiltrate', 'haziness', 'pneumonia',
        'atelectasis', 'airspace', 'densit', 'opacification', 'patchy',
        'lobar', 'segmental', 'airspace disease', 'ground glass',
    ],
    'Cardiomegaly': [
        'cardiomegaly', 'enlarged heart', 'cardiac enlargement',
        'cardiothoracic ratio', 'prominent cardiac', 'increased cardiac size',
        'cardiac silhouette is enlarged', 'cardiac shadow enlarged',
        'borderline cardiomegaly', 'markedly enlarged',
    ],
    'Edema': [
        'edema', 'oedema', 'pulmonary congestion', 'vascular congestion',
        'kerley', 'chf', 'heart failure', 'interstitial prominence',
        'pulmonary vascular', 'redistribution', 'bilateral interstitial',
        'perihilar', 'bat wing', 'butterfly',
    ],
    'Pneumothorax': [
        'pneumothorax', 'collapsed lung', 'pleural air',
        'visceral pleural line', 'pneumo', 'absent lung markings',
        'apical pleural', 'lung collapse', 'pleural line visible',
    ],
}

NEGATION_PATTERNS = re.compile(
    r'\b(no|without|absent|negative for|free of|denies|not seen|'
    r'not demonstrated|no evidence of|no signs? of|no findings? of|'
    r'ruled out|excluded|clear of|cannot identify|fail to identify|'
    r'no definite|no convincing|unlikely)\b', re.IGNORECASE
)

# FIX 2: Removed _CONTRAST_RE entirely.
# Stripping words like "however", "but", "although" was destroying sentence
# coherence and making every BART output look identical.
_INSTRUCTION_RE = re.compile(
    r'^(Write\s+a\s+\d|Write\s+as\s+one|Write\s+professionally|Do\s+not\s+use:|'
    r'Both\s+sources\s+agree\.|Additional\s+clinical\s+detail:|'
    r'Primary\s+area\s+of\s+visual\s+concern:|Findings:.*?information\.)',
    re.IGNORECASE | re.MULTILINE)

def clean_summary(text: str) -> str:
    """
    Clean BART output by stripping leaked prompt instructions only.
    Contrast connectors (however, but, although…) are preserved so the
    generated text retains coherence and varies between outputs.
    """
    if not isinstance(text, str):
        return ''
    # Remove any prompt-instruction lines that leaked into the output
    text = _INSTRUCTION_RE.sub('', text)
    # Normalise whitespace and fix doubled punctuation
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\.\s*\.', '.', text)
    return text.strip(' .,;:')

def clean_report_text(text: str) -> str:
    text = re.sub(r"[*•\-]", "", text)
    return re.sub(r"\s+", " ", text).strip()

def extract_report_text(file_path: str) -> str:
    ext = file_path.split('.')[-1].lower()
    if ext == "pdf":
        text = ""
        try:
            reader = PyPDF2.PdfReader(file_path)
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
        except Exception:
            for img in convert_from_path(file_path):
                text += pytesseract.image_to_string(img)
    else:
        text = pytesseract.image_to_string(Image.open(file_path))
    return clean_report_text(text)

def cxr_intensity_check(image: Image.Image) -> dict:
    img_np = np.array(image.resize((224, 224))).astype(np.float32)
    flags  = []
    if img_np.ndim == 3 and img_np.shape[2] == 3:
        r, g, b = img_np[...,0], img_np[...,1], img_np[...,2]
        ch_std = np.std([r.mean(), g.mean(), b.mean()])
        if ch_std > 20.0:
            flags.append(f'high_color_saturation ({ch_std:.1f})')
        gray = 0.299*r + 0.587*g + 0.114*b
        gs   = gray.std()
        if gs < 25.0:   flags.append(f'low_dynamic_range ({gs:.1f})')
        if gs > 120.0:  flags.append(f'extreme_dynamic_range ({gs:.1f})')
        mb = gray.mean()
        if mb > 220.0:  flags.append(f'too_bright ({mb:.1f})')
        if mb < 10.0:   flags.append(f'too_dark ({mb:.1f})')
    return {
        'passed': len(flags) == 0,
        'flags':  flags,
        'note':   ', '.join(flags) if flags else 'passed'
    }

def describe_region(heatmap: np.ndarray) -> str:
    h, w = heatmap.shape
    r, c  = h // 3, w // 3
    zones = {
        'upper-left lung':  heatmap[:r,    :c],
        'upper-central':    heatmap[:r,    c:2*c],
        'upper-right lung': heatmap[:r,    2*c:],
        'mid-left lung':    heatmap[r:2*r, :c],
        'cardiac region':   heatmap[r:2*r, c:2*c],
        'mid-right lung':   heatmap[r:2*r, 2*c:],
        'lower-left lung':  heatmap[2*r:,  :c],
        'lower-central':    heatmap[2*r:,  c:2*c],
        'lower-right lung': heatmap[2*r:,  2*c:]
    }
    return max(zones, key=lambda k: float(zones[k].mean()))

def _sentence_is_negated(sentence: str) -> bool:
    return bool(NEGATION_PATTERNS.search(sentence))

# FIX 3: Completely rewritten extract_report_diseases.
# Two-pass approach:
#   Pass 1 — sentence-level: match keywords per sentence, respect negation.
#   Pass 2 — full-text window scan: catch mentions that span sentence splits
#             by checking a 80-char lookbehind window for negation signals.
# This handles real-world report styles like "bilateral pleural effusions are
# identified" which were previously missed by the narrow keyword list.
def extract_report_diseases(report_text: str) -> frozenset:
    if not isinstance(report_text, str) or not report_text.strip():
        return frozenset()

    text_lower = report_text.lower()
    found: set = set()

    # Pass 1: sentence-level matching
    sentences = re.split(r'[.!?;]', text_lower)
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        negated = _sentence_is_negated(sent)
        for disease, keywords in DISEASE_KEYWORDS.items():
            if disease == 'Normal' or disease in found:
                continue
            for kw in keywords:
                if kw in sent:
                    if not negated:
                        found.add(disease)
                    break

    # Pass 2: full-text window scan for any still-missing diseases
    # Uses an 80-char lookbehind to check for nearby negation context
    for disease, keywords in DISEASE_KEYWORDS.items():
        if disease == 'Normal' or disease in found:
            continue
        for kw in keywords:
            idx = text_lower.find(kw)
            while idx != -1:
                # Check 80-char window before keyword for negation
                window = text_lower[max(0, idx - 80):idx]
                if not _sentence_is_negated(window):
                    found.add(disease)
                    break
                idx = text_lower.find(kw, idx + 1)
            if disease in found:
                break

    # If nothing was found positively, mark as Normal
    if not found:
        found.add('Normal')

    print(f"[extract_report_diseases] extracted: {found} from text snippet: {text_lower[:150]!r}")
    return frozenset(found)

def jaccard_similarity(set_a: frozenset, set_b: frozenset) -> float:
    if not set_a and not set_b: return 1.0
    if not set_a or not set_b:  return 0.0
    return len(set_a & set_b) / len(set_a | set_b)

# =====================================================
# DISEASE-SPECIFIC CLINICAL LANGUAGE
# =====================================================
DISEASE_CLINICAL_LANGUAGE: Dict[str, Dict[str, str]] = {
    'Effusion': {
        'findings': 'pleural effusion is present',
        'high':     'moderate-to-large pleural effusion with blunting of the costophrenic angle',
        'low':      'small trace pleural effusion, possibly layering dependently',
        'location': 'the pleural space',
    },
    'Opacity': {
        'findings': 'pulmonary opacity is noted',
        'high':     'dense airspace consolidation consistent with pneumonia or significant atelectasis',
        'low':      'patchy airspace opacity, may represent early infiltrate or atelectasis',
        'location': 'the lung parenchyma',
    },
    'Cardiomegaly': {
        'findings': 'the cardiac silhouette is enlarged',
        'high':     'markedly enlarged cardiac silhouette with cardiothoracic ratio exceeding normal limits',
        'low':      'mildly prominent cardiac silhouette, borderline cardiomegaly',
        'location': 'the cardiac shadow',
    },
    'Edema': {
        'findings': 'pulmonary vascular congestion is present',
        'high':     'diffuse bilateral interstitial edema with vascular redistribution and Kerley lines',
        'low':      'mild interstitial prominence suggesting early pulmonary edema',
        'location': 'the pulmonary vasculature',
    },
    'Pneumothorax': {
        'findings': 'pneumothorax is identified',
        'high':     'visible pleural air with absent lung markings and visceral pleural line',
        'low':      'small apical pneumothorax with a thin pleural air stripe',
        'location': 'the pleural space',
    },
    'Normal': {
        'findings': 'no acute cardiopulmonary findings',
        'high':     'the lungs are clear bilaterally with no evidence of consolidation, effusion, or pneumothorax',
        'low':      'no significant acute abnormality identified',
        'location': 'the lungs and cardiac silhouette',
    },
}

CONFIDENCE_DESCRIPTOR = [
    (0.85, 'markedly'),
    (0.70, 'clearly'),
    (0.55, 'likely'),
    (0.40, 'possibly'),
]

def _confidence_word(prob: float) -> str:
    for thresh, word in CONFIDENCE_DESCRIPTOR:
        if prob >= thresh:
            return word
    return 'possibly'

def _severity_key(prob: float) -> str:
    return 'high' if prob >= 0.65 else 'low'


def build_case_c_prompt(predicted_diseases: list, confidences_dict: dict, region: str) -> str:
    non_normal = [d for d in predicted_diseases if d != 'Normal']
    probs = {d: confidences_dict.get(d, 50.0) / 100.0 for d in DISEASES}

    if not non_normal:
        conf_word = _confidence_word(probs.get('Normal', 0.8))
        lang = DISEASE_CLINICAL_LANGUAGE['Normal']
        return (
            f"Chest X-ray interpretation: {lang['high']}. "
            f"The {region} appears within normal limits. "
            f"No pleural effusion, no pneumothorax, no consolidation. "
            f"Cardiac size is {conf_word} normal. "
            f"Impression: no acute cardiopulmonary disease identified."
        )

    if len(non_normal) == 1:
        disease   = non_normal[0]
        prob      = probs.get(disease, 0.6)
        conf_word = _confidence_word(prob)
        sev       = _severity_key(prob)
        lang      = DISEASE_CLINICAL_LANGUAGE.get(disease, {})
        sev_phrase = lang.get(sev, lang.get('findings', disease.lower()))
        location   = lang.get('location', region)
        return (
            f"Chest radiograph findings: {sev_phrase}, "
            f"most prominent in the {region}. "
            f"The imaging demonstrates {conf_word} abnormal opacity in {location}. "
            f"No other acute cardiopulmonary abnormalities are identified. "
            f"Impression: {conf_word} {disease.lower()} based on radiographic appearance."
        )

    ranked  = sorted(non_normal, key=lambda d: probs.get(d, 0), reverse=True)
    primary = ranked[0]
    secondary = ranked[1:]

    primary_prob   = probs.get(primary, 0.7)
    primary_conf   = _confidence_word(primary_prob)
    primary_sev    = _severity_key(primary_prob)
    primary_lang   = DISEASE_CLINICAL_LANGUAGE.get(primary, {})
    primary_phrase = primary_lang.get(primary_sev, primary_lang.get('findings', primary.lower()))

    secondary_parts = []
    for d in secondary:
        p    = probs.get(d, 0.5)
        lang = DISEASE_CLINICAL_LANGUAGE.get(d, {})
        phrase = lang.get('findings', d.lower())
        secondary_parts.append(f"{_confidence_word(p)} {phrase}")

    secondary_str = '; '.join(secondary_parts)

    return (
        f"Chest radiograph demonstrates {primary_phrase}, "
        f"predominantly in the {region}. "
        f"Additionally, {secondary_str}. "
        f"The combination of findings raises concern for {primary.lower()} "
        f"with associated {', '.join(d.lower() for d in secondary)}. "
        f"Impression: {primary_conf} {primary.lower()} with co-existing "
        f"{', '.join(d.lower() for d in secondary)} on this radiograph."
    )


def build_prompt(pred_diseases: list, confidences_dict: dict, region: str,
                 report_text: Optional[str], case: str) -> str:
    if not pred_diseases:
        pred_diseases = ['Normal']

    non_normal  = [d for d in pred_diseases if d != 'Normal']
    disease_str = ', '.join(non_normal) if non_normal else 'no acute cardiopulmonary disease'

    if case == 'A':
        snippet = (report_text or '')[:300].strip()
        return (
            f"Chest radiograph findings: {disease_str} identified, "
            f"most prominent in the {region}. Radiologist notes: {snippet}"
        )

    if case == 'B':
        agreed = []
        if report_text:
            for sent in re.split(r'[.!?]', report_text):
                for d in pred_diseases:
                    kws = DISEASE_KEYWORDS.get(d, [])
                    if any(k in sent.lower() for k in kws):
                        agreed.append(sent.strip())
        supplement = '. '.join(agreed[:2])
        if supplement:
            return (
                f"Chest X-ray demonstrates {disease_str}, "
                f"predominantly in the {region}. {supplement}."
            )
        return (
            f"Chest X-ray demonstrates {disease_str}, "
            f"with visual evidence concentrated in the {region}."
        )

    return build_case_c_prompt(pred_diseases, confidences_dict, region)


# ================= TRANSLATION =======================
_nllb_model:     Optional[PreTrainedModel]         = None
_nllb_tokenizer: Optional[PreTrainedTokenizerBase] = None

NLLB_LANG_CODES = {
    'hindi':  'hin_Deva',
    'telugu': 'tel_Telu',
}

def _load_nllb() -> bool:
    """Lazy-load NLLB model + tokenizer. Returns True on success."""
    global _nllb_model, _nllb_tokenizer
    if _nllb_model is not None and _nllb_tokenizer is not None:
        return True

    print("Loading NLLB-200 translation model (lazy)...")
    try:
        tok = AutoTokenizer.from_pretrained(
            'facebook/nllb-200-distilled-600M', use_fast=False
        )
        _nllb_tokenizer = tok
    except Exception as e:
        print(f"NLLB tokenizer load failed: {e}")
        return False

    try:
        mdl = AutoModelForSeq2SeqLM.from_pretrained(
            'facebook/nllb-200-distilled-600M',
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        _nllb_model = mdl.to(device)  # type: ignore[assignment]
        assert _nllb_model is not None
        _nllb_model.eval()
        print("NLLB loaded successfully.")
        return True
    except Exception as e:
        print(f"NLLB model load failed: {e}")
        _nllb_tokenizer = None
        return False


def translate_summary(text: str, language: str = 'english') -> str:
    lang = language.lower().strip()

    if lang == 'english' or lang not in NLLB_LANG_CODES:
        return text

    if not _load_nllb():
        print("Translation skipped — NLLB model unavailable.")
        return text

    tokenizer = _nllb_tokenizer
    model     = _nllb_model
    assert tokenizer is not None and model is not None

    try:
        tgt_lang_code = NLLB_LANG_CODES[lang]
        tokenizer.src_lang = 'eng_Latn'  # type: ignore[assignment]

        inputs = tokenizer(
            text, return_tensors='pt', truncation=True,
            max_length=512, padding=True
        ).to(device)

        raw_id = tokenizer.convert_tokens_to_ids(tgt_lang_code)
        # convert_tokens_to_ids returns int when given a single string token,
        # but the stub types it as int|list[int]. Cast explicitly to satisfy Pylance.
        target_id: int = raw_id if isinstance(raw_id, int) else int(raw_id[0])

        with torch.no_grad():
            translated_ids = model.generate(  # type: ignore[call-overload]
                **inputs,
                forced_bos_token_id=target_id,
                max_length=256,
                num_beams=4,
                early_stopping=True
            )

        result = tokenizer.decode(translated_ids[0], skip_special_tokens=True)
        return str(result)

    except Exception as e:
        print(f"Translation error: {e}")
        return text


# =====================================================
# RULE-BASED FALLBACK SUMMARY
# Used when BART output is detected as degenerate
# (low vocabulary diversity or too short).
# =====================================================
def _rule_based_summary(pred_diseases: list, confidences: dict, region: str,
                         case: str, jaccard_score: float, user_type: str = 'patient') -> str:
    non_normal = [d for d in pred_diseases if d != 'Normal']
    probs = {d: confidences.get(d, 50.0) / 100.0 for d in pred_diseases}

    if not non_normal:
        if user_type == 'patient':
            return (
                "Good news — your chest X-ray does not show any obvious lung problems. "
                f"The {region} appears normal. However, please follow up with your doctor "
                "to confirm these results and discuss any symptoms you may have."
            )
        return (
            f"No acute cardiopulmonary findings identified. "
            f"The {region} is within normal limits. "
            f"Routing case {case} (Jaccard {jaccard_score:.2f})."
        )

    primary = sorted(non_normal, key=lambda d: probs.get(d, 0), reverse=True)[0]
    primary_prob = probs.get(primary, 0.6)
    conf_word = _confidence_word(primary_prob)
    lang = DISEASE_CLINICAL_LANGUAGE.get(primary, {})
    sev = _severity_key(primary_prob)
    finding = lang.get(sev, lang.get('findings', primary.lower()))

    if user_type == 'patient':
        extra = (f" along with signs of {', '.join(d.lower() for d in non_normal[1:])}"
                 if len(non_normal) > 1 else "")
        return (
            f"Your chest X-ray shows {finding}{extra}, "
            f"most visible in the {region}. "
            "Please consult your doctor for a full evaluation and treatment plan."
        )

    extra = (f" Co-existing findings: {', '.join(d.lower() for d in non_normal[1:])}."
             if len(non_normal) > 1 else "")
    return (
        f"Radiographic findings: {finding}, predominant in the {region}.{extra} "
        f"Routing case {case} (Jaccard {jaccard_score:.2f}). "
        "Correlate with clinical presentation."
    )


# ================= INFERENCE =========================
MSP_THRESHOLD = 0.55

def analyze_xray(image_path: str, report_text: Optional[str] = None,
                 language: str = 'english', user_type: str = 'patient') -> dict:
    """
    Full OOD-aware inference pipeline.
    `language`  — internal full name: 'english' | 'telugu' | 'hindi'
    `user_type` — 'patient' | 'doctor' (used for fallback summary tone)
    `report_text` — extracted report text only (not mixed with symptoms).
    """
    image = Image.open(image_path).convert('RGB')
    img_tensor: torch.Tensor = val_transform(image)  # type: ignore[call-arg]
    tensor = img_tensor.unsqueeze(0).to(device)

    ood_reason  = None
    ood_layers: Dict[str, dict] = {}

    # ── Layer 0: CLIP gatekeeper ──────────────────────────────────────────────
    clip_res = is_chest_xray_clip(image)
    ood_layers['CLIP Gatekeeper'] = clip_res
    if not clip_res['passed']:
        ood_reason = f"CLIP Gatekeeper: {clip_res['note']}"

    # ── Layer 1: Intensity check ──────────────────────────────────────────────
    if ood_reason is None:
        int_res = cxr_intensity_check(image)
        ood_layers['Intensity Check'] = int_res
        if not int_res['passed']:
            ood_reason = f"Intensity Check: {int_res['note']}"

    # ── Get model probs (needed for MSP and classification) ───────────────────
    with torch.no_grad():
        probs = torch.sigmoid(xray_model(tensor)).cpu().numpy()[0]

    # ── Layer 2: Mahalanobis ──────────────────────────────────────────────────
    if ood_reason is None and _mahal_ood is not None and _mahal_ood.threshold is not None:
        mah_res = _mahal_ood.check(tensor)
        ood_layers['Mahalanobis'] = mah_res
        if not mah_res['passed']:
            ood_reason = f"Mahalanobis: {mah_res['note']}"

    # ── Layer 3: MSP ──────────────────────────────────────────────────────────
    if ood_reason is None:
        msp_passed = bool(probs.max() >= MSP_THRESHOLD)
        msp_res = {
            'passed': msp_passed,
            'note':   f"max_prob={probs.max():.3f} (threshold={MSP_THRESHOLD})"
        }
        ood_layers['MSP'] = msp_res
        if not msp_passed:
            ood_reason = f"MSP: {msp_res['note']}"

    ood_passed_checks = [name for name, r in ood_layers.items() if r.get('passed')]
    ood_failed_checks = [
        {'name': name, 'note': r.get('note', '')}
        for name, r in ood_layers.items() if not r.get('passed')
    ]

    if ood_reason:
        return {
            'ood_rejected':      True,
            'ood_reason':        ood_reason,
            'ood_passed_checks': ood_passed_checks,
            'ood_failed_checks': ood_failed_checks,
            'diseases':          [],
            'confidences':       {},
            'summary':           translate_summary(
                                     'Image rejected: does not appear to be a valid chest X-ray.',
                                     language),
            'english_summary':   'Image rejected: does not appear to be a valid chest X-ray.',
            'region':            'N/A',
            'case':              'N/A',
            'jaccard':           0.0,
            'language_display':  LANGUAGE_DISPLAY.get(language, 'English'),
        }

    # ── Classification ────────────────────────────────────────────────────────
    pred_diseases = [DISEASES[i] for i in range(NUM_CLASSES)
                     if probs[i] >= PER_CLASS_THRESHOLDS[i]]
    if not pred_diseases:
        pred_diseases = [DISEASES[int(np.argmax(probs))]]

    confidences = {DISEASES[i]: round(float(probs[i]) * 100, 1) for i in range(NUM_CLASSES)}

    # ── Grad-CAM region ───────────────────────────────────────────────────────
    pos_indices = [i for i in range(NUM_CLASSES) if probs[i] >= PER_CLASS_THRESHOLDS[i]]
    if not pos_indices:
        pos_indices = [int(np.argmax(probs))]

    xray_model.train()
    merged_heatmap = _gradcam.generate_merged(tensor, pos_indices)
    xray_model.eval()
    region = describe_region(merged_heatmap)

    # ── Routing ───────────────────────────────────────────────────────────────
    # FIX 4: Route on report_text alone (pure Jaccard).
    # If no report was uploaded, jaccard_score = 0.0 → Case C (image-only),
    # which is correct and now shows "No reference report" in the UI.
    # When a report IS uploaded, the expanded keyword list + two-pass matching
    # above ensures the disease set from the report is accurately extracted,
    # giving a meaningful Jaccard score and the correct Case (A/B/C).
    predicted_set   = frozenset(pred_diseases)
    report_diseases = extract_report_diseases(report_text) if report_text else frozenset()
    jaccard_score   = jaccard_similarity(predicted_set, report_diseases)

    print(f"[routing] predicted={predicted_set} report={report_diseases} "
          f"jaccard={jaccard_score:.3f}")

    if jaccard_score >= 0.70:
        case = 'A'
    elif jaccard_score >= 0.30:
        case = 'B'
    else:
        case = 'C'

    # ── BART summarization ────────────────────────────────────────────────────
    prompt = build_prompt(pred_diseases, confidences, region, report_text, case)
    enc    = bart_tokenizer(prompt, return_tensors='pt', truncation=True, max_length=512).to(device)

    input_ids      = enc['input_ids']
    attention_mask = enc['attention_mask']
    assert input_ids is not None and attention_mask is not None, \
        "Tokenizer returned None for input_ids or attention_mask"

    with torch.no_grad():
        ids = bart_model.generate(  # type: ignore[call-overload]
            input_ids, attention_mask=attention_mask,
            max_length=120, min_length=40, num_beams=6,
            repetition_penalty=1.4, no_repeat_ngram_size=3,
            early_stopping=True, length_penalty=1.2
        )
    english_summary = clean_summary(bart_tokenizer.decode(ids[0], skip_special_tokens=True))

    # FIX 5: Detect degenerate BART output (low vocabulary diversity or too short)
    # and fall back to a deterministic rule-based summary that varies per input.
    words = english_summary.split()
    unique_ratio = len(set(words)) / max(len(words), 1)
    is_degenerate = unique_ratio < 0.45 or len(english_summary) < 35

    if is_degenerate:
        print(f"[BART] Degenerate output detected (unique_ratio={unique_ratio:.2f}, "
              f"len={len(english_summary)}) — using rule-based fallback.")
        english_summary = _rule_based_summary(
            pred_diseases, confidences, region, case, jaccard_score, user_type
        )

    # ── Translation ───────────────────────────────────────────────────────────
    translated_summary = translate_summary(english_summary, language)

    return {
        'ood_rejected':      False,
        'ood_reason':        None,
        'ood_passed_checks': ood_passed_checks,
        'ood_failed_checks': [],
        'diseases':          pred_diseases,
        'confidences':       confidences,
        'summary':           translated_summary,
        'english_summary':   english_summary,
        'region':            region,
        'case':              case,
        'jaccard':           round(jaccard_score, 3),
        'language_display':  LANGUAGE_DISPLAY.get(language, 'English'),
    }

# ================= AUTH ROUTES ========================
@app.route("/")
def login_page():
    return render_template("index.html")

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name     = request.form["name"]
        email    = request.form["email"].lower()
        password = request.form["password"]
        confirm  = request.form["confirm_password"]
        if len(password) < 8:
            flash("Password must be at least 8 characters.", "signup")
            return redirect(url_for("signup"))
        if password != confirm:
            flash("Passwords do not match.", "signup")
            return redirect(url_for("signup"))
        with sqlite3.connect(DATABASE) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE email=?", (email,))
            if cursor.fetchone():
                flash("Account already exists.", "signup")
                return redirect(url_for("signup"))
            cursor.execute("INSERT INTO users (name, email, password) VALUES (?,?,?)",
                           (name, email, generate_password_hash(password)))
            conn.commit()
        flash("Account created successfully! Please sign in.", "login")
        return redirect(url_for("login_page"))
    return render_template("signup.html")

@app.route("/login", methods=["POST"])
def login():
    email    = request.form["email"].lower()
    password = request.form["password"]
    with sqlite3.connect(DATABASE) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE email=?", (email,))
        user = cursor.fetchone()
    if user and check_password_hash(user[3], password):
        session["user_id"]   = user[0]
        session["user_name"] = user[1]
        return redirect(url_for("upload_page"))
    flash("Invalid credentials.", "login")
    return redirect(url_for("login_page"))

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login_page"))

# ================= UPLOAD PAGE ========================
@app.route("/upload")
def upload_page():
    if "user_id" not in session:
        return redirect(url_for("login_page"))
    return render_template("upload.html")

# ================= TRANSLATE ENDPOINT =================
@app.route("/translate", methods=["POST"])
def translate_route():
    if "user_id" not in session:
        return jsonify({"error": "not logged in"}), 401

    data     = request.get_json(force=True) or {}
    text     = data.get("text", "")
    lang_raw = str(data.get("language", "en"))

    language   = LANGUAGE_CODE_MAP.get(lang_raw, 'english')
    translated = translate_summary(text, language)
    display    = LANGUAGE_DISPLAY.get(language, 'English')

    return jsonify({"translated": translated, "language_display": display})

# ================= MAIN PROCESS =======================
@app.route("/process-upload", methods=["POST"])
def process_upload():
    if "user_id" not in session:
        return redirect(url_for("login_page"))

    user_type      = request.form.get("user_type", "patient")
    lang_raw       = request.form.get("language", "en")
    language       = LANGUAGE_CODE_MAP.get(lang_raw, 'english')
    symptoms       = request.form.get("symptoms", "")
    clinical_notes = request.form.get("clinical_notes", "")

    xray_file   = request.files.get("xray")
    report_file = request.files.get("report")

    if not xray_file or xray_file.filename == "":
        flash("Please upload an X-ray image.", "error")
        return redirect(url_for("upload_page"))

    xray_filename_raw = xray_file.filename or ""
    xray_filename     = secure_filename(xray_filename_raw)
    xray_path         = os.path.join(UPLOAD_FOLDER, xray_filename)
    xray_file.save(xray_path)

    # FIX 4 (continued): report_text is kept strictly separate from symptoms
    # so that Jaccard routing operates only on actual radiologist report content,
    # not on patient-entered symptom text which does not contain radiology keywords.
    report_text: Optional[str] = None
    if report_file and report_file.filename:
        report_filename_raw = report_file.filename or ""
        report_path = os.path.join(UPLOAD_FOLDER, secure_filename(report_filename_raw))
        report_file.save(report_path)
        extracted = extract_report_text(report_path)
        if extracted.strip():
            report_text = extracted
            print(f"[process_upload] Report extracted ({len(report_text)} chars): "
                  f"{report_text[:200]!r}")
        else:
            print("[process_upload] Report file produced empty text — treating as no report.")

    # Symptoms and clinical notes are NOT mixed into report_text.
    # They are not passed to analyze_xray at all — routing must be report-only.
    # If you want symptoms to influence the BART prompt in future, add a separate
    # `symptoms_text` parameter to analyze_xray and build_prompt.

    result = analyze_xray(
        xray_path,
        report_text=report_text,
        language=language,
        user_type=user_type,
    )

    confidence_list = [
        {
            "disease":         d,
            "value":           result["confidences"].get(d, 0.0),
            "above_threshold": d in result["diseases"],
            "threshold":       round(PER_CLASS_THRESHOLDS[i] * 100, 1),
        }
        for i, d in enumerate(DISEASES)
    ]

    return render_template(
        "results.html",
        ood_rejected       = result["ood_rejected"],
        ood_reason         = result.get("ood_reason", ""),
        ood_passed_checks  = result.get("ood_passed_checks", []),
        ood_failed_checks  = result.get("ood_failed_checks", []),
        diseases           = result["diseases"],
        confidence_list    = confidence_list,
        summary            = result["summary"],
        english_summary    = result.get("english_summary", result["summary"]),
        region             = result["region"],
        case               = result["case"],
        jaccard            = result["jaccard"],
        language           = result["language_display"],
        user_type          = user_type,
        xray_filename      = xray_filename,
    )

# ================= FILE SERVING =======================
@app.route('/uploads/<filename>')
def uploaded_file(filename: str):
    return send_from_directory(UPLOAD_FOLDER, filename)

# ================= RUN ================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
