"""Handled loaded-box bimanual transfer task specification (``box``).

Both SO-101 arms grasp opposite exterior handles of an open box carrying 20 loose hex nuts,
lift and carry it onto the centered green shelf without spilling any contents, release cleanly,
and retreat home. Guarded N1 physics certification enforces cavity retention and 3.35 Nm torque caps.
"""
from ..contracts import TaskSpec,SceneSpec,SceneObjectSpec,SkillStepSpec,SyncRuleSpec,PredicateSpec,QualificationRecord
HANDLED_BOX_TASK_ID='handled_loaded_box_source_v1'
HANDLED_BOX_GENERATOR_ID='handled_box_pinned_source_diagnostic_v1'
def build_handled_box_task_spec():
    arms=('left','right')
    objects=(SceneObjectSpec('Box','rigid','two visible exterior grip tabs, original cavity',(0.,-.15,0.),{'length_with_handles':.272,'outer_width':.104,'height_with_handles':.052},.046981635220125786),
             SceneObjectSpec('Shelf','static_fixture','source supporting destination',(0.,0.,0.),{'support_height':.12,'width':.29,'length':.15}),
             *(SceneObjectSpec(f'Nut{i}','rigid','independent source nut; exact reset pose from local bundle',(0.,-.15,.008),{'nominal_flats':.0136,'height':.0064},.001408) for i in range(20)))
    return TaskSpec(task_id=HANDLED_BOX_TASK_ID,display_name='Bimanual handled loaded-box transfer (source-specific diagnostic)',
        language_intent='Both arms lift the open handled box together, move it straight forward onto the centered green shelf without spilling any contents, release and return home.',
        arm_mode='bimanual_coupled',active_arms=arms,default_generator_id=HANDLED_BOX_GENERATOR_ID,
        scene_spec=SceneSpec(scene_id='handled_box_source_layout_v1',frame_convention='world XYZ metres; local external reset bundle provides exact pose; XYZW native',
            objects=objects,required_physics_capabilities=('rigid_body','native_contact_forces','joint_torque_guard'),randomization_axes={},
            notes='Nominal nut positions are schematic only; exact 21-body source-derived reset and action plan are externally hash-pinned. No generic seed randomization.'),
        skill_steps=tuple(SkillStepSpec(name,arms,intent) for name,intent in (
            ('approach','free-motion open straddle'),('close','opposing four-pad grip'),('lift','simultaneous shared-load lift'),
            ('carry','shared rigid-pose transport around base'),('lower','measured shelf support for 0.5 s'),
            ('release','right clears while left holds, then left clears'),('home','both retreat and actual terminal dwell'))),
        sync_rules=(SyncRuleSpec('shared_grip','coupled_geodesic','Four native pad loads maintained throughout lift and carry'),
                    SyncRuleSpec('right_first_release','precedence','Measured right clearance before left release')),
        predicates=(PredicateSpec('four_pad','milestone','Both arms actually grip before lifting',{'min_each_pad_n':.05,'consecutive_substeps':12}),
                    PredicateSpec('no_spill','continuous_shape','All twenty independent nut shapes retained'),
                    PredicateSpec('shelf_support','safety_guard','Measured support maintained through release',{'fraction_loaded_weight_min':.8,'pre_release_substeps':60}),
                    PredicateSpec('home_dwell','milestone','Both arms home, stable supported payload',{'terminal_substeps':121})),
        max_plan_steps=1100,qualification=QualificationRecord(status='unqualified',cpu_verified=True,gpu_physics_qualified=False,gpu_render_qualified=False,
            evidence_summary='A separate exact source-derived handled variant completed one native guarded diagnostic, 843 controls and actual 2.15 s terminal dwell; three actual synchronized camera streams and one standard LeRobot v3 source-specific episode. Static native view also passed. No general factory qualification.',
            blockers=('External exact source-derived assets, reset/tape and original native proof required.', 'New checked-out source requires a fresh three-camera causal record. No generic randomization or Stage2/LeRobot admission.')),
        recommended_physics_backends=('ov_physx',),categories=('source_diagnostic',))
