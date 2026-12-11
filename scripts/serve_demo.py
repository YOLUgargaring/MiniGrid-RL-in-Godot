from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from uuid import uuid4

from environments.minigrid_episode import ENVIRONMENT_IDS, MAX_SEED, MiniGridEpisode
from scripts.demo_policies import DEFAULT_MODEL_CONFIG, PolicyCatalog, load_demo_policies, random_policies
from scripts.q_learning import seed_value


HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_REQUEST_BYTES = 2048


class DemoHandler(BaseHTTPRequestHandler):
    server: DemoServer

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(3)

    def do_GET(self) -> None:
        if self.path == "/api/state":
            self.send_json(HTTPStatus.OK, self.server.snapshot())
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "unknown_route"})

    def do_POST(self) -> None:
        if self.path not in ("/api/reset", "/api/step"):
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "unknown_route"})
            return

        payload = self.read_json()
        if payload is None:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
            return
        if payload.get("revision") != self.server.revision:
            self.send_conflict("stale_state")
            return

        if self.path == "/api/reset":
            env_id = payload.get("environment")
            seed = payload.get("seed")
            if env_id not in ENVIRONMENT_IDS or type(seed) is not int or not 0 <= seed <= MAX_SEED:
                self.send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_environment_or_seed"})
                return
            current = self.server.policy_id if env_id == self.server.episode.env_id else "random"
            policy_id = payload.get("policy", current)
            if not isinstance(policy_id, str) or policy_id not in self.server.policies[env_id]:
                self.send_json(HTTPStatus.BAD_REQUEST, {
                    "error": "invalid_policy", "state": self.server.snapshot(),
                })
                return
            self.server.reset_episode(env_id, seed, policy_id)
        else:
            if self.server.episode.finished:
                self.send_conflict("episode_finished")
                return
            self.server.step()

        self.server.revision = uuid4().hex
        self.send_json(HTTPStatus.OK, self.server.snapshot())

    def read_json(self) -> dict | None:
        if self.headers.get_content_type() != "application/json":
            return None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                return None
            payload = json.loads(self.rfile.read(length))
        except (ValueError, UnicodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def send_conflict(self, error: str) -> None:
        self.send_json(HTTPStatus.CONFLICT, {"error": error, "state": self.server.snapshot()})

    def send_json(self, status: HTTPStatus, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def log_message(self, _format: str, *_args: object) -> None:
        # Keep the terminal readable while playing a step every fraction of a second.
        pass


class DemoServer(HTTPServer):
    """Serve one episode on the local machine in request order."""

    allow_reuse_address = False

    def __init__(
        self, port: int, env_id: str, seed: int, *,
        policies: PolicyCatalog | None = None, policy_id: str = "random",
    ):
        self.policies = policies if policies is not None else random_policies()
        if policy_id not in self.policies[env_id]:
            choices = ", ".join(self.policies[env_id])
            raise ValueError(f"policy {policy_id!r} is unavailable for {env_id}. Choose from {choices}.")
        self.policy_id = policy_id
        self.episode = MiniGridEpisode(env_id, seed)
        self.revision = uuid4().hex
        super().__init__((HOST, port), DemoHandler)

    def reset_episode(self, env_id: str, seed: int, policy_id: str = "random") -> None:
        new_episode = MiniGridEpisode(env_id, seed)
        self.episode.close()
        self.episode = new_episode
        self.policy_id = policy_id

    def step(self) -> None:
        choose_action = self.policies[self.episode.env_id][self.policy_id].act
        action = choose_action(self.episode) if choose_action is not None else None
        self.episode.step(action)

    def snapshot(self) -> dict:
        return self.episode.snapshot() | {
            "revision": self.revision,
            "environments": list(ENVIRONMENT_IDS),
            "policy": self.policy_id,
            "policies": {
                env_id: [{"id": name, "label": policy.label} for name, policy in entries.items()]
                for env_id, entries in self.policies.items()
            },
        }

    def server_close(self) -> None:
        super().server_close()
        self.episode.close()


def add_demo_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--env", choices=ENVIRONMENT_IDS, default=ENVIRONMENT_IDS[-1])
    parser.add_argument("--seed", type=seed_value, default=42)
    parser.add_argument("--policy", default="random", help="Policy ID to select on startup.")
    parser.add_argument("--models", type=Path, default=DEFAULT_MODEL_CONFIG, help="Map-to-checkpoint JSON file.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local MiniGrid service for Godot.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    add_demo_arguments(parser)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be within 1..65535")

    try:
        server = DemoServer(args.port, args.env, args.seed, policies=load_demo_policies(args.models), policy_id=args.policy)
    except (OSError, ValueError, EOFError) as error:
        parser.exit(1, f"Cannot start demo: {error}\n")
    with server:
        print(f"MindGrid demo: http://{HOST}:{server.server_port} | Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nMindGrid demo stopped.")


if __name__ == "__main__":
    main()
