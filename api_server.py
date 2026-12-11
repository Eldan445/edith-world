import gc
import io
import math
import os
import secrets

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch
from fastapi import FastAPI, Header, HTTPException, Depends, UploadFile, File, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from tokenizers import Tokenizer

from edith_brain import EDITHBrain
from edith_language import EDITHLanguageCortex, precompute_rope_freqs

torch.set_num_threads(1)

app = FastAPI(title="EDITH Dual-Cortex Multimodal Assistant API", version="2.3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"detail": f"EDITH neural core error: {str(exc)}"},
        headers={"Access-Control-Allow-Origin": "*"},
    )


RAW_KEYS = os.getenv("EDITH_API_KEYS", "edith_live_dev_key_12345")
VALID_API_KEYS = {k.strip() for k in RAW_KEYS.split(",") if k.strip()}

DEVICE = torch.device("cpu")
DEPLOY_CKPT_PATH = os.getenv("EDITH_V2_CHECKPOINT", "edith_v2_deploy.pt")
TOKENIZER_PATH = os.getenv("EDITH_TOKENIZER", "edith_tokenizer.json")


def get_stage_name(world_steps: int, lang_steps: int) -> str:
    if lang_steps > 0:
        return f"EDITH v2.3 • Dual-Cortex ({world_steps:,} Earth + {lang_steps:,} Lang)"
    return f"EDITH v1 • World Core ({world_steps:,} Earth steps)"


world_brain = EDITHBrain(obs_dim=24, action_dim=7).to(DEVICE)
world_brain.eval()

# Initialize on 'meta' device (0 bytes RAM) before streaming weights from disk
with torch.device("meta"):
    lang_brain = EDITHLanguageCortex(vocab_size=8192, max_seq_len=256)

tokenizer: Tokenizer | None = None
world_trained_steps = 0
lang_trained_steps = 0
symbol_stats: dict = {}

if os.path.exists(TOKENIZER_PATH):
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

if os.path.exists(DEPLOY_CKPT_PATH):
    ckpt = torch.load(DEPLOY_CKPT_PATH, map_location=DEVICE, mmap=True, weights_only=False)
    world_brain.load_state_dict(ckpt["world_model_state"])
    world_trained_steps = int(ckpt.get("world_steps", 0))
    symbol_stats = ckpt.get("symbol_stats", {})

    if "lang_model_state" in ckpt:
        raw_lang = ckpt["lang_model_state"]
        for name, _ in list(lang_brain.named_parameters(remove_duplicate=False)):
            src_key = name if name in raw_lang else ("tok_emb.weight" if name == "lm_head.weight" else None)
            if src_key and src_key in raw_lang:
                tensor_cpu = raw_lang[src_key].detach().to(device=DEVICE, dtype=torch.float32)
                parts = name.split(".")
                mod = lang_brain
                for p in parts[:-1]:
                    mod = getattr(mod, p)
                setattr(mod, parts[-1], torch.nn.Parameter(tensor_cpu, requires_grad=False))

        # Tie lm_head to the loaded CPU tok_emb.weight and free the duplicate tensor
        lang_brain.lm_head.weight = lang_brain.tok_emb.weight
        assert not any(p.is_meta for p in lang_brain.parameters()), "Meta parameter remained!"
        cos, sin = precompute_rope_freqs(512 // 8, 256 + 8)
        lang_brain.rope_cos = cos.to(DEVICE)
        lang_brain.rope_sin = sin.to(DEVICE)
        lang_trained_steps = int(ckpt.get("lang_steps", 0))
        del raw_lang

    del ckpt
    gc.collect()

    if lang_trained_steps > 0:
        # Quantize one Transformer block at a time so peak RAM never spikes
        for i in range(len(lang_brain.blocks)):
            lang_brain.blocks[i] = torch.ao.quantization.quantize_dynamic(
                lang_brain.blocks[i], {torch.nn.Linear}, dtype=torch.qint8
            )
            gc.collect()
        lang_brain.world_bridge = torch.ao.quantization.quantize_dynamic(
            lang_brain.world_bridge, {torch.nn.Linear}, dtype=torch.qint8
        )
        gc.collect()

lang_brain.eval()

SESSION_MEMORY: dict[str, torch.Tensor] = {}

ACTION_LABELS = [
    "MOVE_ROAD_0", "MOVE_ROAD_1", "MOVE_ROAD_2",
    "MOVE_ROAD_3", "MOVE_ROAD_4", "MOVE_ROAD_5",
    "REST_AND_FORAGE",
]


def decode_emergent_symbol(sym_idx: int) -> str:
    stats = symbol_stats.get(sym_idx) or symbol_stats.get(str(sym_idx)) or {}
    count = int(stats.get("count", 0))
    if count == 0:
        return "UNGROUNDED_TOKEN"
    avg_energy = float(stats.get("avg_energy", 0.5))
    shelter_rate = float(stats.get("shelter_hits", 0)) / count
    if avg_energy < 0.40:
        return "LOW_ENERGY_DISTRESS"
    if shelter_rate >= 0.285:
        return "ACTIVE_SHELTER_SEEKING"
    if avg_energy >= 0.72:
        return "OPTIMAL_CRUISING_TRANSIT"
    return "EXPLORATION_AND_FORAGING"


def verify_api_key(x_api_key: str = Header(..., alias="X-API-Key")) -> str:
    if not any(secrets.compare_digest(x_api_key, k) for k in VALID_API_KEYS):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    return x_api_key


def inspect_attachment(filename: str, content_type: str, raw_bytes: bytes) -> tuple[str, list[float]]:
    ext = os.path.splitext(filename.lower())[1]
    size_kb = len(raw_bytes) / 1024.0
    obs = [0.65] * 24

    if content_type.startswith("image/") or ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}:
        from PIL import Image, ImageStat

        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        w, h = img.size
        stat = ImageStat.Stat(img)
        r_mean, g_mean, b_mean = [c / 255.0 for c in stat.mean]
        r_std, g_std, b_std = [c / 128.0 for c in stat.stddev]
        luminance = 0.299 * r_mean + 0.587 * g_mean + 0.114 * b_mean
        contrast = (r_std + g_std + b_std) / 3.0

        dominant = "balanced"
        if r_mean > g_mean + 0.08 and r_mean > b_mean + 0.08:
            dominant = "warm red/amber"
        elif g_mean > r_mean + 0.08 and g_mean > b_mean + 0.08:
            dominant = "natural green"
        elif b_mean > r_mean + 0.08 and b_mean > g_mean + 0.08:
            dominant = "cool blue/cyan"

        obs[0] = round(luminance, 3)
        obs[1] = round(min(1.0, contrast), 3)
        obs[2] = round((r_mean + b_mean) / 2.0, 3)
        obs[6] = 1.0 if luminance > 0.45 else 0.0

        summary = (
            f"[Image: {filename} | {w}x{h}px | Brightness: {luminance*100:.0f}% | "
            f"Contrast: {contrast*100:.0f}% | Tone: {dominant}]"
        )
        return summary, obs

    if content_type.startswith("video/") or ext in {".mp4", ".mov", ".webm", ".avi", ".mkv"}:
        sample = raw_bytes[:65_536]
        if sample:
            mean_val = sum(sample) / (len(sample) * 255.0)
            var_val = sum(((b / 255.0) - mean_val) ** 2 for b in sample) / len(sample)
            temporal_variance = math.sqrt(var_val)
        else:
            mean_val, temporal_variance = 0.5, 0.25

        obs[0] = round(mean_val, 3)
        obs[4] = round(min(2.0, temporal_variance * 3.0), 3)
        obs[5] = round(min(2.0, size_kb / 2048.0), 3)

        summary = (
            f"[Video Stream: {filename} | Size: {size_kb/1024:.2f} MB | "
            f"Temporal Motion Activity: {temporal_variance*100:.1f}%]"
        )
        return summary, obs

    extracted_text = ""
    if ext == ".pdf" or content_type == "application/pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [p.extract_text() or "" for p in reader.pages[:4]]
        extracted_text = "\n".join(pages).strip()
        summary = f"[PDF Document: {filename} ({len(reader.pages)} pages)]\n{extracted_text[:900]}"
    else:
        extracted_text = raw_bytes.decode("utf-8", errors="replace").strip()
        summary = f"[File: {filename} ({size_kb:.1f} KB)]\n{extracted_text[:900]}"

    obs[0] = 0.85
    obs[7] = min(1.0, len(extracted_text) / 2000.0)
    return summary, obs


def _run_world_step(session_id: str, observation: list[float]):
    hx = SESSION_MEMORY.get(session_id, torch.zeros(1, world_brain.hidden_dim, device=DEVICE))
    obs_tensor = torch.tensor([observation], dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        logits, value, next_hx, sym_one_hot = world_brain(obs_tensor, hx, temperature=0.5)
        action_idx = int(torch.argmax(logits, dim=-1).item())
        sym_idx = int(torch.argmax(sym_one_hot, dim=-1).item())
        act_oh = torch.nn.functional.one_hot(torch.tensor([action_idx]), num_classes=7).float()
        pred_next_obs, _ = world_brain.predict_world(next_hx, act_oh)

    SESSION_MEMORY[session_id] = next_hx
    telemetry = {
        "agent": "EDITH",
        "evolution_stage": get_stage_name(world_trained_steps, lang_trained_steps),
        "action_id": action_idx,
        "action_name": ACTION_LABELS[action_idx],
        "emergent_symbol": f"SYM_{sym_idx:02d}",
        "emergent_meaning": decode_emergent_symbol(sym_idx),
        "predicted_vitals_next": pred_next_obs[0, :3].tolist(),
        "predicted_survival_value": round(float(value.item()), 4),
    }
    return telemetry, next_hx


def _generate_assistant_reply(user_prompt: str, next_hx: torch.Tensor, max_tokens: int = 64, temperature: float = 0.7) -> str:
    if tokenizer is None or lang_trained_steps == 0:
        return "Language cortex offline. Check edith_v2_deploy.pt and edith_tokenizer.json."

    formatted = f"<|user|>\n{user_prompt}\n<|edith|>\n"
    input_ids = torch.tensor([tokenizer.encode(formatted).ids], dtype=torch.long, device=DEVICE)
    input_ids = input_ids[:, -160:]
    clamped_tokens = max(16, min(max_tokens, 64))

    out_ids = lang_brain.generate(
        input_ids,
        world_hx=next_hx,
        max_new_tokens=clamped_tokens,
        temperature=temperature,
        top_k=40,
        eos_token_id=3,
    )
    new_tokens = out_ids[0, input_ids.shape[1]:].tolist()
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return reply if reply else "Telemetry processed. Standing by for your next instruction."


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: str = "default"
    messages: list[ChatMessage]
    observation: list[float] | None = None
    max_tokens: int = 64
    temperature: float = 0.7


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "online",
        "agent": "EDITH",
        "world_steps": world_trained_steps,
        "trained_steps": world_trained_steps,
        "lang_steps": lang_trained_steps,
        "language_cortex_active": tokenizer is not None and lang_trained_steps > 0,
        "evolution_stage": get_stage_name(world_trained_steps, lang_trained_steps),
    }


@app.post("/v1/edith/reset", dependencies=[Depends(verify_api_key)])
def reset_session(session_id: str = "default"):
    SESSION_MEMORY.pop(session_id, None)
    return {"status": "reset", "session_id": session_id}


@app.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
def edith_chat(req: ChatRequest):
    obs = req.observation if req.observation and len(req.observation) == 24 else [0.75] * 24
    telemetry, next_hx = _run_world_step(req.session_id, obs)

    user_prompt = "Hello EDITH"
    for msg in reversed(req.messages):
        if msg.role == "user" and msg.content.strip():
            user_prompt = msg.content.strip()
            break

    reply_text = _generate_assistant_reply(user_prompt, next_hx, req.max_tokens, req.temperature)
    return {
        "object": "chat.completion",
        "model": "edith-dual-cortex-v2.3",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}}],
        "telemetry": telemetry,
    }


@app.post("/v1/chat/multimodal", dependencies=[Depends(verify_api_key)])
async def edith_multimodal(
    session_id: str = Form("default"),
    prompt: str = Form("Analyze the attached media or file."),
    max_tokens: int = Form(64),
    temperature: float = Form(0.7),
    files: list[UploadFile] = File(default=[]),
    _: str = Depends(verify_api_key),
):
    attachment_summaries = []
    combined_obs = [0.75] * 24

    for f in files:
        raw = await f.read()
        summary, obs = inspect_attachment(f.filename or "attachment", f.content_type or "", raw)
        attachment_summaries.append(summary)
        combined_obs = obs

    telemetry, next_hx = _run_world_step(session_id, combined_obs)
    enriched_prompt = prompt.strip()
    if attachment_summaries:
        enriched_prompt = f"{enriched_prompt}\n\nAttached Context:\n" + "\n".join(attachment_summaries)

    reply_text = _generate_assistant_reply(enriched_prompt, next_hx, max_tokens, temperature)
    return {
        "object": "chat.completion",
        "model": "edith-dual-cortex-v2.3",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}}],
        "attachments_analyzed": [s.splitlines()[0] for s in attachment_summaries],
        "telemetry": telemetry,
    }

