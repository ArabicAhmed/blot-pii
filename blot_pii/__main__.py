"""Allow running Blot-PII via `python -m blot_pii`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
