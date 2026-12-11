from configs import doorkey


EMPTY_ENVIRONMENTS = ("MiniGrid-Empty-5x5-v0", "MiniGrid-Empty-Random-6x6-v0")
DQN_ENVIRONMENTS = (*EMPTY_ENVIRONMENTS, *doorkey.ENVIRONMENTS)
STEPS = 40_000
SEED = 42
HIDDEN_SIZE = 128
LEARNING_RATE = 0.0005
GAMMA = 0.90
BUFFER_SIZE = 30_000
BATCH_SIZE = 64
WARMUP_STEPS = 1_000
TRAIN_EVERY = 4
TARGET_EVERY = 500
EPSILON_END = 0.05
EPSILON_DECAY_STEPS = 16_000
PER_ALPHA = 0.6
PER_BETA_START = 0.4
PER_BETA_END = 1.0
PER_EPSILON = 1e-5
EVAL_EVERY = 2_500
EVAL_EPISODES = {
    EMPTY_ENVIRONMENTS[0]: 1, EMPTY_ENVIRONMENTS[1]: 48,
} | dict.fromkeys(doorkey.ENVIRONMENTS, doorkey.EVAL_EPISODES)
EVAL_SEED = 10_000
TEST_SEED = 20_000
DEVICE = "cpu"
CPU_THREADS = 1
OUTPUT_ROOT = "experiments/dqn"

TRAIN_DEFAULTS = {
    "steps": STEPS, "gamma": GAMMA, "buffer_size": BUFFER_SIZE, "warmup_steps": WARMUP_STEPS,
    "epsilon_decay_steps": EPSILON_DECAY_STEPS, "eval_every": EVAL_EVERY,
}
ENVIRONMENT_DEFAULTS = {
    env_id: {
        "steps": doorkey.STEPS, "gamma": doorkey.GAMMA, "buffer_size": doorkey.DQN_BUFFER_SIZE,
        "warmup_steps": doorkey.DQN_WARMUP_STEPS, "epsilon_decay_steps": doorkey.DQN_EPSILON_DECAY_STEPS,
        "eval_every": doorkey.EVAL_EVERY,
    }
    for env_id in doorkey.ENVIRONMENTS
}
TEST_EPISODES = EVAL_EPISODES | dict.fromkeys(doorkey.ENVIRONMENTS, doorkey.HOLDOUT_EPISODES)
