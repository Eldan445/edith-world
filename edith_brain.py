import torch
import torch.nn as nn
import torch.nn.functional as F


def orthogonal_init(module: nn.Module, gain: float = 1.0):
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class EDITHBrain(nn.Module):
    """
    100% From-Scratch Neural Architecture for EDITH.
    Zero pretrained weights. Learns physics, curiosity, survival, and
    discrete symbolic tokens purely from Earth interaction.
    """
    def __init__(self, obs_dim: int = 24, action_dim: int = 7, hidden_dim: int = 256, vocab_size: int = 32):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.vocab_size = vocab_size

        # 1. Sensory Encoder
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        # 2. Temporal Working Memory
        self.memory = nn.GRUCell(hidden_dim, hidden_dim)

        # 3. Forward World Model (predicts next sensory state + reward)
        self.world_predictor = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, obs_dim + 1),
        )

        # 4. Random Network Distillation (RND) for Intrinsic Curiosity
        self.rnd_target = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )
        for p in self.rnd_target.parameters():
            p.requires_grad = False  # Frozen random reference

        self.rnd_predictor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
        )

        # 5. Emergent Proto-Language Head (Discrete 32-token Gumbel-Softmax bottleneck)
        self.symbol_head = nn.Linear(hidden_dim, vocab_size)

        # 6. Actor-Critic Policy Heads
        self.actor = nn.Linear(hidden_dim + vocab_size, action_dim)
        self.critic = nn.Linear(hidden_dim + vocab_size, 1)

        # Initialize all weights tabula rasa
        self.apply(lambda m: orthogonal_init(m, gain=1.0))
        orthogonal_init(self.actor, gain=0.01)

    def forward(self, obs: torch.Tensor, hx: torch.Tensor, temperature: float = 1.0):
        z = self.encoder(obs)
        next_hx = self.memory(z, hx)

        # Emit discrete emergent symbol via straight-through Gumbel-Softmax
        symbol_logits = self.symbol_head(next_hx)
        symbol_one_hot = F.gumbel_softmax(symbol_logits, tau=temperature, hard=True)

        # Condition decisions on both recurrent state and emitted internal symbol
        cognitive_state = torch.cat([next_hx, symbol_one_hot], dim=-1)
        action_logits = self.actor(cognitive_state)
        value = self.critic(cognitive_state)

        return action_logits, value, next_hx, symbol_one_hot

    def compute_intrinsic_curiosity(self, next_obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            target_feat = self.rnd_target(next_obs)
        pred_feat = self.rnd_predictor(next_obs)
        # Intrinsic reward = prediction surprise on novel Earth states
        intrinsic_reward = F.mse_loss(pred_feat, target_feat, reduction="none").mean(dim=-1)
        return intrinsic_reward

    def predict_world(self, hx: torch.Tensor, action_one_hot: torch.Tensor):
        pred = self.world_predictor(torch.cat([hx, action_one_hot], dim=-1))
        return pred[:, :-1], pred[:, -1]  # predicted_next_obs, predicted_reward