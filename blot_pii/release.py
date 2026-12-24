"""Default checkpoint for this package release. Custom repos use their own revision."""
from typing import Optional

MODEL_ID = "ArabicAhmed/blot-pii"
MODEL_REVISION = "f137a4b56396e2d5fba610a3f790520d42168040"


def checkpoint_revision(model_id_or_dir: str, revision: Optional[str]) -> Optional[str]:
    if revision is not None:
        return revision
    return MODEL_REVISION if str(model_id_or_dir) == MODEL_ID else None
