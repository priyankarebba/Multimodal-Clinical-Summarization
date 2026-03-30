from transformers import BartForConditionalGeneration, BartTokenizer
import torch, os, shutil

BART_PATH = "xray_models_v5/bart_cxr_finetuned"
OUT_PATH  = "xray_models_v5/bart_cxr_converted"

print("Loading tokenizer...")
tok = BartTokenizer.from_pretrained(BART_PATH)

print("Loading model (this may take a while)...")
model = BartForConditionalGeneration.from_pretrained(
    BART_PATH,
    use_safetensors=False,   # force .bin loading, skip safetensors
)

print("Saving in pytorch_bin format...")
os.makedirs(OUT_PATH, exist_ok=True)
model.save_pretrained(OUT_PATH, safe_serialization=False)  # saves as .bin
tok.save_pretrained(OUT_PATH)
print("Done! Converted model saved to:", OUT_PATH)