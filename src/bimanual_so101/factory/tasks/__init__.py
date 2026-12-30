"""Built-in task templates registry for SO-101 Data Factory."""

from __future__ import annotations

from ..contracts import TaskSpec
from .bimanual_cloth_fold import (
    BIMANUAL_CLOTH_TASK_ID,
    build_bimanual_cloth_fold_task_spec,
)
from .bimanual_cube_sort import BIMANUAL_SORT_TASK_ID, build_bimanual_cube_sort_task_spec
from .legacy_cloth_unavailable import CLOTH_FOLD_TASK_ID, build_cloth_half_fold_task_spec
from .cooperative_stack_bimanual import (
    COOP_BIMANUAL_TASK_ID,
    build_cooperative_stack_bimanual_task_spec,
)
from .cooperative_stack_cpu import (
    TASK_ID as COOPERATIVE_STACK_TASK_ID,
    build_cooperative_stack_task_spec,
)
from .cooperative_stack_native import (
    COOPERATIVE_STACK_NATIVE_TASK_ID,
    build_cooperative_stack_native_task_spec,
)
from .handled_box import HANDLED_BOX_TASK_ID, build_handled_box_task_spec
from .cube_handover import build_cube_handover_task_spec
from .cube_stack import CUBE_STACK_TASK_ID, build_cube_stack_task_spec
from .multicolor_cube_sort import (
    MULTICOLOR_SORT_TASK_ID,
    build_multicolor_cube_sort_task_spec,
)


from .supported_three.task import task_spec as supported_three_spec

def _build_registry() -> dict[str, TaskSpec]:
    specs = (
        build_cube_handover_task_spec(),
        build_cube_stack_task_spec(),
        build_cooperative_stack_task_spec(),
        build_cooperative_stack_native_task_spec(),
        build_bimanual_cube_sort_task_spec(),
        build_cloth_half_fold_task_spec(),
        build_multicolor_cube_sort_task_spec(),
        build_bimanual_cloth_fold_task_spec(),
        build_cooperative_stack_bimanual_task_spec(),
        supported_three_spec(),
        build_handled_box_task_spec(),
    )
    return {spec.task_id: spec for spec in specs}


TASK_REGISTRY: dict[str, TaskSpec] = _build_registry()


def list_tasks() -> list[TaskSpec]:
    return [TASK_REGISTRY[k] for k in sorted(TASK_REGISTRY)]


def get_task_spec(task_id: str) -> TaskSpec:
    if task_id not in TASK_REGISTRY:
        raise KeyError(f"Unknown task_id {task_id!r}; expected one of {sorted(TASK_REGISTRY)}")
    return TASK_REGISTRY[task_id]


__all__ = [
    "BIMANUAL_CLOTH_TASK_ID",
    "BIMANUAL_SORT_TASK_ID",
    "CLOTH_FOLD_TASK_ID",
    "COOPERATIVE_STACK_NATIVE_TASK_ID",
    "COOPERATIVE_STACK_TASK_ID",
    "COOP_BIMANUAL_TASK_ID",
    "CUBE_STACK_TASK_ID",
    "MULTICOLOR_SORT_TASK_ID",
    "HANDLED_BOX_TASK_ID",
    "build_handled_box_task_spec",
    "TASK_REGISTRY",
    "build_bimanual_cloth_fold_task_spec",
    "build_bimanual_cube_sort_task_spec",
    "build_cloth_half_fold_task_spec",
    "build_cooperative_stack_bimanual_task_spec",
    "build_cooperative_stack_native_task_spec",
    "build_cooperative_stack_task_spec",
    "build_cube_handover_task_spec",
    "build_cube_stack_task_spec",
    "build_multicolor_cube_sort_task_spec",
    "get_task_spec",
    "list_tasks",
]
