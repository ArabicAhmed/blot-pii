"""Default checkpoint for this package release. Custom repos use their own revision."""
from typing import Optional

MODEL_ID = "ArabicAhmed/blot-pii"
MODEL_REVISION = "583e2e54eb6070443bde9c380695a24c2ff582ab"


def checkpoint_revision(model_id_or_dir: str, revision: Optional[str]) -> Optional[str]:
    if revision is not None:
        return revision
    return MODEL_REVISION if str(model_id_or_dir) == MODEL_ID else None
