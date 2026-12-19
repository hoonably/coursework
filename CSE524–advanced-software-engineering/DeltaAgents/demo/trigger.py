"""Start a fresh demo inference from a Codex chat or a local terminal."""

import argparse
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=("sol", "qwen"))
    cli.add_argument("--port", type=int, default=8765)
    args = cli.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    req = Request(f"{base}/api/live/trigger/{args.model}", data=b"",
                  headers={"Origin": base, "X-Mutation-Replay": "model"})
    try:
        with urlopen(req, timeout=5) as response:
            run = json.load(response)
    except HTTPError as exc:
        try:
            msg = json.load(exc)["message"]
        except (ValueError, KeyError):
            msg = f"HTTP {exc.code}. Start demo/serve.py with --live."
        cli.exit(1, f"{msg}\n")
    except (TimeoutError, URLError) as exc:
        cli.exit(1, f"Cannot reach the demo at {base}. Start demo/serve.py --live. {exc}\n")
    print(f"Started {args.model} run {run['id']}. Open viewers will follow the live stream at {base}/ko.")


if __name__ == "__main__":
    main()
