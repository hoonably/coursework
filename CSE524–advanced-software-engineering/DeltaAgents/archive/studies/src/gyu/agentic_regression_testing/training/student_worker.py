"""Serve batch decisions over the parent's private stdin/stdout pipes."""

from argparse import ArgumentParser
import json
import sys

from pipeline.decision_student import ACTIONS
from training.distilbert import BASE_MODEL, Encoder, inference, load_head


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base", default=BASE_MODEL)
    args = parser.parse_args()
    encoder = Encoder(args.base, threads=6)
    head = load_head(args.checkpoint)
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        rows = json.loads(line)
        actions = [ACTIONS[index] for index in inference(head, encoder.encode(rows), rows)]
        print(json.dumps({"actions": actions}), flush=True)


if __name__ == "__main__":
    main()
