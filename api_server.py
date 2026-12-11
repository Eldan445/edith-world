import os
import secrets
import torch
from fastapi import FastAPI, Header, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from edith_brain import EDITHBrain

app = FastAPI(title="EDITH Uncensored World-Model API", version="1.2.0")

# Allow web frontends and mobile apps to call EDITH directly
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Set EDITH_API_KEYS in Render's Environment Variables (comma-separated for multiple keys)
RAW_KEYS = os.getenv("EDITH_API_KEYS", "edith_live_dev_key_12345")
VALID_API_KEYS = {k.strip() for k in RAW_KEYS.split(",") if k.strip()}

DEVICE = torch.device("cpu")
CHECKPOINT_PATH = os.getenv("EDITH_CHECKPOINT", "edith_checkpoint.pt")


def get_stage_name(total_steps: int) -> str:
    if total_steps < 50_000:
        return "Stage 0: Newborn (Random Motor Noise)"
    if total_steps < 250_000:
        return "Stage 1: Sensory-Motor Awakening"
    if total_steps < 1_000_000:
        return "Stage 2: Strategic Survival & Weather Adaptation"
    return "Stage 3: Emergent Symbolic Grounding"


# Initialize brain and load trained checkpoint
brain = EDITHBrain(obs_dim=24, action_dim=7).to(DEVICE)
brain.eval()
total_trained_steps = 0
symbol_stats: dict = {}

if os.path.exists(CHECKPOINT_PATH):
    ckpt = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    brain.load_state_dict(ckpt["model_state"])
    total_trained_steps = int(ckpt.get("total_steps", 0))
    symbol_stats = ckpt.get("symbol_stats", {})

# Persistent recurrent working memory per session_id
SESSION_MEMORY: dict[str, torch.Tensor] = {}

ACTION_LABELS = [
    "MOVE_ROAD_0",
    "MOVE_ROAD_1",
    "MOVE_ROAD_2",
    "MOVE_ROAD_3",
    "MOVE_ROAD_4",
    "MOVE_ROAD_5",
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


@app.get("/health")
def health():
    return {
        "status": "online",
        "agent": "EDITH",
        "checkpoint_loaded": os.path.exists(CHECKPOINT_PATH),
        "trained_steps": total_trained_steps,
        "evolution_stage": get_stage_name(total_trained_steps),
    }


@app.post("/v1/edith/reset", dependencies=[Depends(verify_api_key)])
def reset_session(session_id: str = "default"):
    SESSION_MEMORY.pop(session_id, None)
    return {"status": "reset", "session_id": session_id}


@app.post("/v1/edith/step", dependencies=[Depends(verify_api_key)])
def edith_step(req: TelemetryRequest):
    if len(req.observation) != 24:
        raise HTTPException(status_code=400, detail="Observation must contain exactly 24 floats.")

    hx = SESSION_MEMORY.get(req.session_id, torch.zeros(1, brain.hidden_dim, device=DEVICE))
    obs_tensor = torch.tensor([req.observation], dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        logits, value, next_hx, sym_one_hot = brain(obs_tensor, hx, temperature=0.5)
        action_idx = int(torch.argmax(logits, dim=-1).item())
        sym_idx = int(torch.argmax(sym_one_hot, dim=-1).item())

        act_oh = torch.nn.functional.one_hot(torch.tensor([action_idx]), num_classes=7).float()
        pred_next_obs, _ = brain.predict_world(next_hx, act_oh)

    SESSION_MEMORY[req.session_id] = next_hx
    grounded_meaning = decode_emergent_symbol(sym_idx)

    return {
        "agent": "EDITH",
        "evolution_stage": get_stage_name(total_trained_steps),
        "action_id": action_idx,
        "action_name": ACTION_LABELS[action_idx],
        "emergent_symbol": f"SYM_{sym_idx:02d}",
        "emergent_meaning": grounded_meaning,
        "predicted_vitals_next": pred_next_obs[0, :3].tolist(),
        "predicted_survival_value": round(float(value.item()), 4),
    }


@app.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
def edith_chat(req: ChatRequest):
    obs = req.observation if req.observation and len(req.observation) == 24 else [0.5] * 24
    step_out = edith_step(TelemetryRequest(session_id=req.session_id, observation=obs))

    reply_text = (
        f"[EDITH | {step_out['evolution_stage']}]\n"
        f"• Emergent Signal: {step_out['emergent_symbol']} ({step_out['emergent_meaning']})\n"
        f"• Chosen Action: {step_out['action_name']}\n"
        f"• Predicted Next Vitals (Energy/Hydration/Thermal): "
        f"{[round(v, 3) for v in step_out['predicted_vitals_next']]}"
    )
    return {
        "object": "chat.completion",
        "model": "edith-tabula-rasa-v1",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": reply_text}}],
        "telemetry": step_out,
    }