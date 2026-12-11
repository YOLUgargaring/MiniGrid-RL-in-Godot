import argparse
import os
from pathlib import Path
import shutil
import subprocess
from threading import Thread

from scripts.demo_policies import PROJECT_ROOT, load_demo_policies
from scripts.serve_demo import DemoServer, add_demo_arguments


LOCAL_STEAM_GODOT = Path(
    "D:/SteamLibrary/steamapps/common/Godot Engine/godot.windows.opt.tools.64.exe"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Open the Godot demo with its local Python service.")
    parser.add_argument("--godot", type=Path, help="Path to the Godot 4 executable.")
    add_demo_arguments(parser)
    args = parser.parse_args()

    engine = args.godot
    if engine is None:
        command = shutil.which("godot") or shutil.which("godot4")
        engine = Path(command) if command else LOCAL_STEAM_GODOT
    if not engine.is_file():
        parser.error("Godot 4 was not found. Pass --godot with the path to its executable.")

    try:
        server = DemoServer(
            0, args.env, args.seed, policies=load_demo_policies(args.models), policy_id=args.policy,
        )
    except (OSError, ValueError, EOFError) as error:
        parser.exit(1, f"Cannot start demo: {error}\n")

    with server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1})
        worker.start()
        try:
            print(f"MindGrid demo: http://127.0.0.1:{server.server_port}", flush=True)
            return subprocess.call(
                [str(engine.resolve()), "--path", str(PROJECT_ROOT / "godot")],
                env=os.environ | {"MINDGRID_PORT": str(server.server_port)},
            )
        finally:
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    raise SystemExit(main())
