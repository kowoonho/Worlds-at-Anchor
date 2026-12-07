"""Captions of a two-agent window with Qwen3-VL: the prompt, the answer parser and the per-agent text.

One call per window sees five frames of each agent's target chunk and returns a JSON object with
    scene   what both views share: environment, lighting, weather, main structures and their arrangement
    view1   what is specific to the first agent's view (owner)
    view2   the same for the second agent's view (partner)
Camera motion is never described (the model gets every camera explicitly). The text encoded for agent a is
"<scene> <view_a>", so the shared part is identical for both agents. The style sentence and its word budget are drawn
per window; an answer that talks about the images or the camera, compares the views in time or drops a field is
rejected and asked again with a new style.
"""
import json
import random
import re
from dataclasses import asdict, dataclass

PROMPT_VERSION = "scene_view_v3_noperson"
TILE = (448, 256)                       # size of every image handed to Qwen3-VL

# (style sentence, scene word budget, scene sentences)
STYLE_TEMPLATES = (
    ("Write a concise, literal caption.", 80, "1-2"),
    ("Write a detailed, cinematic caption.", 160, "2-4"),
    ("Write a calm, observational caption.", 140, "2-3"),
    ("Write a thorough, descriptive caption.", 200, "3-5"),
    ("Write a compact, vivid caption.", 100, "1-2"),
    ("Write a rich, immersive caption.", 140, "2-3"),
)
VIEW_MAX_WORDS = 40

_BODY = """{style}

The first five images are one view of a place over a few seconds, in order.
The last five images are a second view of the same place at the same time, in order.

Return exactly one JSON object with three string fields:

"scene": what the two views have in common -- the kind of environment, lighting,
weather and atmosphere, and the main structures and objects with how they are
arranged relative to each other. Write it so it is true from either view.

"view1": what is specific to the first view and not already in scene -- objects,
structures or surfaces that appear only there or are far more prominent there,
and where they sit (foreground, left, right, center, distance). Write it as one
or two plain sentences about the place, as if continuing the scene description.

"view2": the same for the second view.

Rules:
- Do not describe any camera movement, motion, panning, tilting or zooming anywhere.
- The two views are simultaneous: never compare them in time (no "now", "then",
  "later", "closer than before") and never say what one shows that the other hides.
- Describe the place itself: do not use "perspective", "viewer", "the frame",
  "revealed" or "shown".
- Do not repeat in view1 or view2 anything already said in scene.
- Do not contradict scene in view1 or view2.
- Do NOT mention the camera, the camera operator, videographer, photographer, or
  any person holding or operating a camera.
- Never mention images, frames, views, viewpoints, or that these are descriptions.
- scene: at most {scene_words} words, {scene_sentences} sentences.
  view1 and view2: at most {view_words} words and 1 to 2 sentences each.
- Output plain text inside the JSON, no markdown, nothing before or after the object."""

# words that mean the answer talks about the pictures instead of the place
FORBIDDEN = re.compile(
    r"\b(image|images|photo|photos|picture|pictures|screenshot|the frame|in frame|"
    r"camera|cameras|viewpoint|viewpoints|first view|second view|"
    r"the (first|second|top|bottom) (row|view)|"
    r"pans?|panning|tilts?|tilting|zooms?|zooming|dolly|dollies|tracking shot|"
    r"videographer|photographer|camera operator|cameraman)\b",
    re.IGNORECASE,
)
# "From this perspective, ..." carries nothing about the place: stripped instead of rejected
LEADING_META = re.compile(
    r"^(from|in) (this|that|the) (perspective|viewpoint|vantage point|angle|view|position|side)[,:]?\s*",
    re.IGNORECASE,
)
TEMPORAL = re.compile(r"\b(now|then|later|earlier|before|afterwards|previously)\b", re.IGNORECASE)

# relaxed parsing (last attempt): the frequent meta words are rewritten into place language instead of rejected
RELAX_WORDS = (
    # comparisons between the two views: the phrase says where, not what -- drop or neutralise
    (re.compile(r"\s*,?\s*\b(in|of|from|as seen in|visible in) the (first|second) (view|row)\b", re.IGNORECASE), ""),
    (re.compile(r"\bthe first (view|row)\b", re.IGNORECASE), "one side"),
    (re.compile(r"\bthe second (view|row)\b", re.IGNORECASE), "the other side"),
    # 'before' is a preposition in "stand before the gate"; make it spatial
    (re.compile(r"\bbefore\b", re.IGNORECASE), "in front of"),
    (re.compile(r"\s*\blater\b,?", re.IGNORECASE), ""),
    (re.compile(r"\bin (the )?frame\b", re.IGNORECASE), "in view"),
    (re.compile(r"\bthe frame\b", re.IGNORECASE), "the view"),
    (re.compile(r"\bthe cameras?\b", re.IGNORECASE), "the vantage point"),
    (re.compile(r"\bcameras?\b", re.IGNORECASE), "viewer"),
    (re.compile(r"\b(images?|photos?|pictures?|screenshots?)\b", re.IGNORECASE), "view"),
    (re.compile(r"\b(viewpoints?|perspective)\b", re.IGNORECASE), "vantage point"),
)
RELAX_DROP = re.compile(r"\s*\b(now|then|earlier|afterwards|previously)\b,?", re.IGNORECASE)


class CaptionFormatError(ValueError):
    """The answer is not a usable scene / view1 / view2 object."""


@dataclass(frozen=True)
class PromptSpec:
    style: str
    style_index: int
    scene_words: int
    scene_sentences: str
    view_words: int
    version: str
    text: str

    def record(self):
        d = asdict(self)
        d.pop("text")
        return d


def build_prompt(rng):
    """Draw a style and fill the prompt."""
    i = rng.randrange(len(STYLE_TEMPLATES))
    style, words, sentences = STYLE_TEMPLATES[i]
    text = _BODY.format(style=style, scene_words=words, scene_sentences=sentences, view_words=VIEW_MAX_WORDS)
    return PromptSpec(style, i, words, sentences, VIEW_MAX_WORDS, PROMPT_VERSION, text)


def relax_field(text):
    """Rewrite meta words in one field; returns ``(text, edits)``."""
    edits = []
    for hit in RELAX_DROP.finditer(text):
        edits.append(f"drop {hit.group(1)!r}")
    text = RELAX_DROP.sub("", text)
    for pat, repl in RELAX_WORDS:
        def _sub(m, repl=repl):
            w = m.group(0)
            edits.append(f"{w!r}->{repl!r}")
            if not repl:
                return ""
            return repl[:1].upper() + repl[1:] if w[:1].isupper() else repl
        text = pat.sub(_sub, text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    if text:
        text = text[:1].upper() + text[1:]
    return text, edits


def parse_caption(raw, spec, relaxed=False):
    """Model answer -> {"scene", "view1", "view2"} (each trimmed to its word budget); raises CaptionFormatError."""
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"\s*```$", "", re.sub(r"^```(?:json)?\s*", "", s)).strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        raise CaptionFormatError("no JSON object in the answer")
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise CaptionFormatError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise CaptionFormatError("answer is not a JSON object")
    out = {}
    for key, budget in (("scene", spec.scene_words), ("view1", spec.view_words), ("view2", spec.view_words)):
        if key not in obj or not str(obj[key]).strip():
            raise CaptionFormatError(f"missing field {key}")
        val = " ".join(" ".join(str(obj[key]).strip().split()).split()[:budget])
        if key != "scene":
            val = LEADING_META.sub("", val)
            val = val[:1].upper() + val[1:] if val else val
        out[key] = val
    edits = []
    if relaxed:
        for key in ("scene", "view1", "view2"):
            out[key], e = relax_field(out[key])
            edits += [f"{key}: {x}" for x in e]
            if not out[key]:
                raise CaptionFormatError(f"{key} empty after relaxation")
    for key, val in out.items():
        hit = FORBIDDEN.search(val)
        if hit:
            raise CaptionFormatError(f"{key} mentions {hit.group(0)!r}")
    for key in ("view1", "view2"):
        hit = TEMPORAL.search(out[key])
        if hit:
            raise CaptionFormatError(f"{key} compares in time: {hit.group(0)!r}")
    if edits:
        out["relaxed_edits"] = edits
    return out


def compose_texts(fields):
    """(owner text, partner text) = scene + view, what each agent's text context encodes."""
    scene = fields["scene"].rstrip()
    if scene and scene[-1] not in ".!?":
        scene += "."
    return f"{scene} {fields['view1']}", f"{scene} {fields['view2']}"


def load_captions(path):
    """Captions file(s) (a jsonl, or a directory of captions*.jsonl) -> {(clip_dir, start): (owner text, partner text)}.
    Rows with "ok": false are skipped; a later row wins."""
    from pathlib import Path
    path = Path(path)
    out = {}
    for p in ([path] if path.is_file() else sorted(path.glob("captions*.jsonl"))):
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("ok", True) and "scene" in r:
                out[(r["clip_dir"], int(r["start"]))] = compose_texts(r)
    return out


# ---------------------------------------------------------------- Qwen3-VL
def load_qwen(path, device):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
    return model, AutoProcessor.from_pretrained(path)


def ask(model, processor, images, prompt, device, max_new_tokens=320):
    """One greedy answer for the prompt followed by the images (PIL)."""
    content = [{"type": "text", "text": prompt}] + [{"type": "image"} for _ in images]
    chat = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                         add_generation_prompt=True)
    inputs = processor(text=[chat], images=images, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.05)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


def caption_window(model, processor, images, rng, device, retries=3, relax_last=1):
    """images: the owner's five frames then the partner's -> the caption row fields ("ok": False when every attempt
    was rejected). The last `relax_last` attempts parse relaxed."""
    err = raw = None
    for attempt in range(retries):
        spec = build_prompt(rng)
        raw = ask(model, processor, images, spec.text, device)
        try:
            relaxed = attempt >= retries - relax_last
            return {**spec.record(), **parse_caption(raw, spec, relaxed), "raw": raw, "ok": True,
                    "attempts": attempt + 1, "relaxed": relaxed}
        except CaptionFormatError as exc:
            err = str(exc)
    return {**spec.record(), "ok": False, "error": err, "raw": raw, "attempts": retries}
