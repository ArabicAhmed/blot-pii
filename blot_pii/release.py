"""Default checkpoint for this package release. Custom repos use their own revision."""
from typing import Optional

MODEL_ID = "ArabicAhmed/blot-pii"
MODEL_REVISION = "46d061d94da61c33f29e5ef09a0b00cf218eb64b"


def checkpoint_revision(model_id_or_dir: str, revision: Optional[str]) -> Optional[str]:
    if revision is not None:
        return revision
    return MODEL_REVISION if str(model_id_or_dir) == MODEL_ID else None
