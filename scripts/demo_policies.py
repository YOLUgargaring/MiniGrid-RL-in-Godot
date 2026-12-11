from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path

from configs.dqn import DQN_ENVIRONMENTS
from configs.ppo import PPO_ENVIRONMENTS
from environments.learning_observation import observation_spec
from environments.minigrid_episode import ENVIRONMENT_IDS, MiniGridEpisode
from scripts.q_learning import EMPTY_ENV, load_q_agent, q_state


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_CONFIG = PROJECT_ROOT / "configs" / "demo_models.json"


@dataclass(frozen=True)
class DemoPolicy:
    label: str
    act: Callable[[MiniGridEpisode], int] | None = None


PolicyCatalog = dict[str, dict[str, DemoPolicy]]


def random_policies() -> PolicyCatalog:
    return {env_id: {"random": DemoPolicy("随机智能体")} for env_id in ENVIRONMENT_IDS}


def load_q_policy(path: Path, env_id: str) -> DemoPolicy:
    with closing(MiniGridEpisode(env_id, seed=0)) as episode:
        model = load_q_agent(path, episode)
    return DemoPolicy("Q-table", lambda episode: model.act(q_state(episode)))


def load_dqn_policy(path: Path, env_id: str) -> DemoPolicy:
    from agents.dqn import greedy_action, load_checkpoint

    model, _, _ = load_checkpoint(path, expected_env=env_id)
    encode = observation_spec(env_id).encode
    return DemoPolicy("DQN（MLP）", lambda episode: greedy_action(model, encode(episode)))


def load_ppo_policy(path: Path, env_id: str) -> DemoPolicy:
    from agents.ppo import greedy_action, load_checkpoint

    model, _, _ = load_checkpoint(path, expected_env=env_id)
    encode = observation_spec(env_id).encode
    return DemoPolicy("PPO（MLP）", lambda episode: greedy_action(model, encode(episode)))


# Register new policy types here and add their checkpoints by map in the JSON file.
POLICY_LOADERS = {
    "q_table": ((EMPTY_ENV,), load_q_policy),
    "dqn": (DQN_ENVIRONMENTS, load_dqn_policy),
    "ppo": (PPO_ENVIRONMENTS, load_ppo_policy),
}


def load_demo_policies(manifest: Path = DEFAULT_MODEL_CONFIG) -> PolicyCatalog:
    catalog = random_policies()
    configured = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(configured, dict):
        raise ValueError(f"expected a map-to-policy object in {manifest}")

    for env_id, entries in configured.items():
        if env_id not in catalog or not isinstance(entries, dict):
            raise ValueError(f"invalid demonstration map in {manifest}: {env_id}")
        for policy_id, checkpoint in entries.items():
            if policy_id not in POLICY_LOADERS or not isinstance(checkpoint, str) or not checkpoint:
                raise ValueError(f"invalid policy or checkpoint path in {manifest}: {policy_id}")
            environments, loader = POLICY_LOADERS[policy_id]
            if env_id not in environments:
                name = "Q-table" if policy_id == "q_table" else policy_id
                raise ValueError(f"{name} is unavailable for {env_id}")
            path = PROJECT_ROOT / checkpoint
            if path.is_file():
                catalog[env_id][policy_id] = loader(path, env_id)
            else:
                print(f"Model unavailable for {env_id}: {path}", flush=True)

    return catalog
