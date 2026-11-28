# Step 12: general gesture names for each letter shape, from a pretrained vision-language model (CLIP, zero-shot)
import json
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLIP_NAME = "openai/clip-vit-base-patch32"
clip = CLIPModel.from_pretrained(CLIP_NAME).to(dev).eval()
proc = CLIPProcessor.from_pretrained(CLIP_NAME)

# Candidate names (name shown in the app -> how it is described to the model). Edit freely.
GESTURES = {
    "OK":          "OK sign with the thumb and index finger forming a circle",
    "Thumbs up":   "thumbs up",
    "Not OK":      "thumbs down",
    "Hello":       "open palm waving hello",
    "Stop":        "stop sign with the palm facing forward",
    "Peace":       "peace sign with two fingers",
    "Fist":        "closed fist",
    "Pointing":    "pointing with the index finger",
    "Call me":     "call me sign with the thumb and little finger extended",
    "Rock on":     "rock on sign with the index and little finger raised",
    "Crossed":     "crossed fingers",
    "One":         "number one with a single finger raised",
    "Three":       "number three with three fingers raised",
    "Four":        "number four with four fingers raised",
    "Five":        "number five with all five fingers spread",
    "Pinch":       "pinch with the fingertips together",
    "Flat hand":   "flat hand with the fingers together",
    "Claw":        "curved hand shaped like the letter C",
}
TEMPLATES = ["a photo of a hand making a {}", "a close-up photo of a hand showing a {}"]
names = list(GESTURES)

text_tokens = []
for t in TEMPLATES:
    tk = proc(text=[t.format(GESTURES[n]) for n in names], return_tensors="pt", padding=True)
    text_tokens.append({k: v.to(dev) for k, v in tk.items() if k in ("input_ids", "attention_mask")})

@torch.no_grad()
def clip_probs(pil_images):
    pix = proc(images=pil_images, return_tensors="pt")["pixel_values"].to(dev)
    logits = 0
    for tk in text_tokens:                                   # average the two prompt templates
        out = clip(input_ids=tk["input_ids"], attention_mask=tk["attention_mask"], pixel_values=pix)
        logits = logits + out.logits_per_image
    return (logits / len(text_tokens)).softmax(dim=-1).cpu().numpy()

# 60 random TRAINING images per letter (whole image, already squashed to a square in the cache)
X = np.load(OUT / "cache_256.npy")
rng = np.random.default_rng(0)
train_idx = idx["train"]
probs = {}
for ci, c in enumerate(classes):
    pool = train_idx[y_all[train_idx] == ci]
    pick = rng.choice(pool, min(60, len(pool)), replace=False)
    probs[c] = np.concatenate([clip_probs([Image.fromarray(X[i]) for i in pick[s:s + 30]]) for s in range(0, len(pick), 30)])

rows = []
for c in classes:
    mean = probs[c].mean(0); order = np.argsort(-mean)
    rows.append((c, names[order[0]], mean[order[0]], (probs[c].argmax(1) == order[0]).mean(),
                 names[order[1]], mean[order[1]], names[order[2]], mean[order[2]]))
tab = pd.DataFrame(rows, columns=["letter", "top name", "mean prob", "consistency", "2nd", "2nd prob", "3rd", "3rd prob"])

# Each name may be used by only one letter (best match wins); weak matches stay unassigned
MIN_PROB, MIN_CONSISTENCY = 0.35, 0.60
assigned, used = {c: None for c in classes}, set()
for _, r in tab.sort_values("mean prob", ascending=False).iterrows():
    if r["mean prob"] >= MIN_PROB and r["consistency"] >= MIN_CONSISTENCY and r["top name"] not in used:
        assigned[r["letter"]] = r["top name"]; used.add(r["top name"])
tab["assigned name"] = tab["letter"].map(assigned)

print("CLIP zero-shot gesture names per letter (60 training images each)")
print(tab.round(2).to_string(index=False))
print("\nAssigned:", sum(v is not None for v in assigned.values()), "of", len(classes), "letters")
print("Letters without a name:", [c for c, v in assigned.items() if v is None])

tab.to_csv(OUT / "letter_gesture_names.csv", index=False)
json.dump(assigned, open(OUT / "gesture_names.json", "w"), indent=1)

# One example image per letter with its assigned name
fig, axes = plt.subplots(4, 6, figsize=(13, 9.5))
for ax, (ci, c) in zip(axes.ravel(), enumerate(classes)):
    i = rng.choice(train_idx[y_all[train_idx] == ci])
    ax.imshow(X[i]); ax.axis("off")
    r = tab.iloc[ci]
    ax.set_title(f"{c}: {assigned[c] or '(no name)'}\n(best match: {r['top name']} {r['mean prob']:.0%})", fontsize=9)
plt.suptitle("General gesture name for each letter shape (pretrained CLIP, zero-shot)")
plt.tight_layout(); plt.savefig(IMAGES / "gesture_names.png", dpi=130, bbox_inches="tight"); plt.show()
