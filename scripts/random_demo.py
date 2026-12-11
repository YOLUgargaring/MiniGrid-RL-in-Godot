import argparse

from environments.minigrid_episode import ENVIRONMENT_IDS, MAX_SEED, MiniGridEpisode


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the random MiniGrid policy in the terminal.")
    parser.add_argument("--env", choices=ENVIRONMENT_IDS, default=ENVIRONMENT_IDS[0])
    parser.add_argument("--seed", type=int, default=42, help="Seed for the first episode.")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--trace-steps", type=int, default=0, help="Print the first N steps per episode.")
    args = parser.parse_args()
    if args.episodes < 1 or args.trace_steps < 0:
        parser.error("episodes must be positive and trace-steps must be nonnegative")
    if args.seed < 0 or args.seed + args.episodes - 1 > MAX_SEED:
        parser.error(f"each episode seed must be within 0..{MAX_SEED}")

    episode = MiniGridEpisode(args.env, args.seed)
    successes = 0
    returns = []
    lengths = []
    try:
        print(f"{args.env} | random policy | {episode.env.action_space}")
        for index in range(args.episodes):
            seed = args.seed + index
            if index:
                episode.reset(seed)
            while not episode.finished:
                episode.step()
                if episode.steps <= args.trace_steps:
                    print(
                        f"  step={episode.steps:3}  action={episode.last_action.name:7} "
                        f"pos={episode.position}  direction={episode.observation['direction']} "
                        f"reward={episode.reward:.4f}"
                    )
            successes += int(episode.success)
            returns.append(episode.total_reward)
            lengths.append(episode.steps)
            print(
                f"episode={index + 1} seed={seed} steps={episode.steps} "
                f"return={episode.total_reward:.4f} success={episode.success} "
                f"terminated={episode.terminated} truncated={episode.truncated}"
            )
        print(
            f"successes={successes}/{args.episodes} "
            f"mean_return={sum(returns) / args.episodes:.4f} "
            f"mean_steps={sum(lengths) / args.episodes:.1f}"
        )
    finally:
        episode.close()


if __name__ == "__main__":
    main()
