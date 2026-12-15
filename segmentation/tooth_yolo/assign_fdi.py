from __future__ import annotations


def run(*_args, **_kwargs) -> None:
    raise NotImplementedError(
        "FDI assignment is deferred to phase 2. Set fdi_assignment.enabled=false for phase 1."
    )
