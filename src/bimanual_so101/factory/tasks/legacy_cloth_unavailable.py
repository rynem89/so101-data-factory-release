"""Release-only compatibility metadata: the unlicensed legacy cloth implementation is absent.

No geometry, controller, cloth metric, trajectory, simulation or export is implemented.
"""
from ..contracts import QualificationRecord, SceneObjectSpec, SceneSpec, SkillStepSpec, PredicateSpec, TaskSpec
CLOTH_FOLD_TASK_ID="cloth_half_fold_v0"
CLOTH_FOLD_GENERATOR_ID="soft_mimic_bilinear_v0"
ALLOWED_CLOTH_OVERRIDES=frozenset()
BLOCKER="EXCLUDED FROM PUBLIC RELEASE: legacy cloth prototype unavailable; no live, CPU plan or export"
def build_cloth_half_fold_task_spec():
    return TaskSpec(
        task_id=CLOTH_FOLD_TASK_ID,display_name="Legacy cloth fold (unavailable)",
        language_intent="Unavailable compatibility identifier, not an implemented task",
        arm_mode="bimanual_coupled",active_arms=("left","right"),default_generator_id=CLOTH_FOLD_GENERATOR_ID,
        scene_spec=SceneSpec("legacy_cloth_unavailable_metadata_only","no executable frame",
            (SceneObjectSpec("UnavailableCloth","deformable_surface","unimplemented metadata", (0.,0.,0.),{}),),
            ("deformable_surface_cloth",),{},notes=BLOCKER),
        skill_steps=(SkillStepSpec("unavailable",("left","right"),BLOCKER),),sync_rules=(),
        predicates=(PredicateSpec("unavailable","safety_guard",BLOCKER),),max_plan_steps=1,
        qualification=QualificationRecord("unqualified",False,False,False,evidence_summary=BLOCKER,blockers=(BLOCKER,)),
        recommended_physics_backends=(),categories=("nominal","randomized","default"))
def validate_cloth_overrides(scene_overrides):
    if scene_overrides: raise ValueError(BLOCKER)
    return {}
class SoftMimicClothFoldGenerator:
    generator_id=CLOTH_FOLD_GENERATOR_ID
    generator_family="soft_mimic_bilinear"
    supported_tasks=(CLOTH_FOLD_TASK_ID,)
    qualification=QualificationRecord("blocked",False,False,False,evidence_summary=BLOCKER,blockers=(BLOCKER,))
    def plan_episode(self,*args,**kwargs):
        raise NotImplementedError(BLOCKER)
