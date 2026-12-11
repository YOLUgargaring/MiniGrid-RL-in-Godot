from configs import dqn as comparison, doorkey


PPO_ENVIRONMENTS = comparison.DQN_ENVIRONMENTS
STEPS = comparison.STEPS
SEED = comparison.SEED
HIDDEN_SIZE = comparison.HIDDEN_SIZE
GAMMA = comparison.GAMMA
EVAL_EVERY = comparison.EVAL_EVERY
EVAL_EPISODES = comparison.EVAL_EPISODES
EVAL_SEED = comparison.EVAL_SEED
TEST_SEED = comparison.TEST_SEED
DEVICE = comparison.DEVICE
CPU_THREADS = comparison.CPU_THREADS

ROLLOUT_STEPS = 250
BATCH_SIZE = 64
EPOCHS = 6
LEARNING_RATE = 0.0003
GAE_LAMBDA = 0.95
CLIP_RATIO = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
MAX_GRAD_NORM = 0.5
PBRS_PHI_NO_KEY = -0.30
PBRS_PHI_HAS_KEY = -0.20
PBRS_PHI_UNLOCKED = -0.05
OUTPUT_ROOT = "experiments/ppo"

TRAIN_DEFAULTS = {
    "steps": STEPS, "gamma": GAMMA, "learning_rate": LEARNING_RATE, "clip_ratio": CLIP_RATIO,
    "eval_every": EVAL_EVERY,
}
ENVIRONMENT_DEFAULTS = {
    env_id: {
        "steps": doorkey.STEPS, "gamma": doorkey.GAMMA, "learning_rate": doorkey.PPO_LEARNING_RATE,
        "clip_ratio": doorkey.PPO_CLIP_RATIO, "eval_every": doorkey.EVAL_EVERY,
    }
    for env_id in doorkey.ENVIRONMENTS
}
TEST_EPISODES = comparison.TEST_EPISODES
