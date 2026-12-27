"""Allow only the unused training default to resolve during config registration."""

from contextlib import contextmanager
import os
from pathlib import Path
import sys
from unittest.mock import patch


@contextmanager
def register_configs_offline():
    if os.environ.get("ALOHA_UAI_OFFLINE_REGISTRATION") != "1":
        yield
        return
    from cosmos_policy._src.imaginaire.utils import checkpoint_db

    upstream = checkpoint_db.get_checkpoint_path
    uri = "hf://nvidia/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt"
    reference = (
        Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        / "models--nvidia--Cosmos-Predict2-2B-Video2World"
        / "snapshots/f50c09f5d8ab133a90cac3f4886a6471e9ba3f18/model-480p-16fps.pt"
    )

    def resolve(request, *args, **kwargs):
        if (
            request == uri
            and sys._getframe(1).f_globals.get("__name__")
            == "cosmos_policy.config.experiment.cosmos_policy_experiment_configs"
        ):
            # Model loading replaces the config default with the official ALOHA asset path.
            # This path is not fabricated and any unexpected attempted load still fails.
            return str(reference)
        return upstream(request, *args, **kwargs)

    with patch.object(checkpoint_db, "get_checkpoint_path", resolve):
        yield
