"""Default checkpoint for this package release. Custom repos use their own revision."""
from typing import Optional

MODEL_ID = "DoodleInk/blot-pii"
MODEL_REVISION = "14f6f9d06181f1c66011754abfba2ebabebd7784"


def checkpoint_revision(model_id_or_dir: str, revision: Optional[str]) -> Optional[str]:
    if revision is not None:
        return revision
    return MODEL_REVISION if str(model_id_or_dir) in (MODEL_ID, "ArabicAhmed/blot-pii") else None
