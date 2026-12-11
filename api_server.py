import gc
import os
import secrets
import torch
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from tokenizers import Tokenizer

from edith_brain import EDITHBrain
from edith_language import EDITHLanguageCortex

app = FastAPI(title="EDITH Dual-Cortex World & AI-Specialist API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

RAW_KEYS = os.getenv("EDITH_API_KEYS", "edith_live_dev_key_12345")
VALID_API_KEYS = {k.strip() for k in RAW_KEYS.split(",") if k.strip()}

DEVICE = torch.device("cpu")
DEPLOY_CKPT_PATH = os.getenv("EDITH_V2_CHECKPOINT", "edith_v2_deploy.pt")
TOKENIZER_PATH = os.getenv("EDITH_TOKENIZER", "edith_tokenizer.json")


def get_stage_name(world_steps: int, lang_steps: int) -> str:
    if lang_steps > 0:
        return f"Stage 4: Dual-Cortex AI Specialist ({world_steps:,} Earth + {lang_steps:,} Lang steps)"
    if world_steps < 250_000:
        return "Stage 1: Sensory-Motor Awakening"
    return "Stage 2: Strategic Survival & Weather Adaptation"


world_brain = EDITHBrain(obs_dim=24, action_dim=7).to(DEVICE)
world_brain.eval()

lang_brain = EDITHLanguageCortex(vocab_size=8192, max_seq_len=512).to(DEVICE)
lang_brain.eval()

tokenizer: Tokenizer | None = None
world_trained_steps = 0
lang_trained_steps = 0
symbol_stats: dict = {}

if os.path.exists(TOKENIZER_PATH):
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

if os.path.exists(DEPLOY_CKPT_PATH):
    ckpt = torch.load(DEPLOY_CKPT_PATH, map_location=DEVICE, weights_only=False)
    world_brain.load_state_dict(ckpt["world_model_state"])
    world_trained_steps = int(ckpt.get("world_steps", 0))
    symbol_stats = ckpt.get("symbol_stats", {})

    if "lang_model_state" in ckpt:
        lang_state = {k: v.float() for k, v in ckpt["lang_model_state"].items()}
        lang_brain.load_state_dict(lang_state)
        lang_trained_steps = int(ckpt.get("lang_steps", 0))
        del lang_state

    del ckpt
    gc.collect()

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


class TelemetryRequest(BaseModel):
    session_id: str = "default"
    observation: list[float]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    session_id: str = "default"
    messages: list[ChatMessage]
    observation: list[float] | None = None
    max_tokens: int = 140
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


@app.post("/v1/edith/step", dependencies=[Depends(verify_api_key)])
def edith_step(req: TelemetryRequest):
    if len(req.observation) != 24:
        raise HTTPException(status_code=400, detail="Observation must contain exactly 24 floats.")
    telemetry, _ = _run_world_step(req.session_id, req.observation)
    return telemetry


@app.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
def edith_chat(req: ChatRequest):
    obs = req.observation if req.observation and len(req.observation) == 24 else [0.5] * 24
    telemetry, next_hx = _run_world_step(req.session_id, obs)

    user_prompt = ""
    for msg in reversed(req.messages):
        if msg.role == "user" and msg.content.strip():
            user_prompt = msg.content.strip()
            break

    if tokenizer is not None and lang_trained_steps > 0 and user_prompt:
        formatted = f"<|user|>\n{user_prompt}\n<|edith|>\n"
        input_ids = torch.tensor([tokenizer.encode(formatted).ids], dtype=torch.long, device=DEVICE)
        input_ids = input_ids[:, -320:]
        max_new = max(16, min(req.max_tokens, 220))

        out_ids = lang_brain.generate(
            input_ids,
            world_hx=next_hx,
            max_new_tokens=max_new,
            temperature=req.temperature,
            top_k=40,
            eos_token_id=3,
        )
        new_tokens = out_ids[0, input_ids.shape[1]:].tolist()
        reply_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if not reply_text:
            reply_text = f"[{telemetry['emergent_symbol']} • {telemetry['emergent_meaning']}]"
    else:
        reply_text = (
            f"[{telemetry['emergent_symbol']} | {telemetry['emergent_meaning']}]\n"
            f"Action: {telemetry['action_name']}"
        )

    return {
        "object": "chat.completion",
        "model": "edith-dual-cortex-v2",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}}],
        "telemetry": telemetry,
    }
