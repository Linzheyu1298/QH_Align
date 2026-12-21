#!/usr/bin/env python3
"""Compose a pinned USD scene for rendering."""
import argparse
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time
from . import storage as core
from .storage import CACHE, ROOT



from pxr import Gf,Sdf,Usd,UsdGeom,UsdShade,UsdLux


def main(args):
    assets=CACHE/'scene_assets/geniesim_assets'
    config=CACHE/'code/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark'
    job=None;generation={};camera_delta=None;pose_noise=None;material_choices=[]
    task='pick_block_color';instance=next(x['original_scene_instance'] for x in args.jobs if x['task_name']==task);tag='pick_block_color'
    if args.job_index is not None:
        import yaml
        job=args.jobs[args.job_index]
        task=job['task_name'];instance=job['original_scene_instance'];tag=f"job_{args.job_index:03d}"
        task_name=yaml.safe_load(Path(job['source_yaml']).read_text())['benchmark']['task_name']
    else:task_name='table_task_1_g2_op'
    evaluation=json.loads((config/f'benchmark/config/eval_tasks/{task_name}.json').read_text())
    root=CACHE/'renderer_inputs'/tag;root.mkdir(parents=True,exist_ok=True)
    stage=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1)
    source_scene=CACHE/f'scene_overrides/{task}/{instance}/scene.usda'
    background=assets/evaluation['scene']['scene_usd'].lstrip('/')
    robot=assets/'robot/G2_omnipicker/robot_fix.usda'
    for path,source in (('/World',background),('/Workspace',source_scene),('/genie',robot)):
        if not source.is_file():raise RuntimeError(('original configured USD source file absent',str(source)))
        prim=stage.DefinePrim(path,'Xform');prim.GetReferences().AddReference(str(source))
    prim=stage.GetPrimAtPath('/genie');x=UsdGeom.Xformable(prim);x.ClearXformOpOrder()
    pose=evaluation['robot']['robot_init_pose']['workspace_00']
    pose=copy.deepcopy(pose)
    fk_path=ROOT/'audit/render_preflight/source_robot_FK.json'
    fk=json.loads(fk_path.read_text()) if fk_path.exists() else None
    states=None
    if job:
        import torch
        from .scene_replay import ArticulationReplay,matrix_quaternion,tensor,euler_xyz_degrees
        with nullcontext():
            rng=torch.Generator(device='cuda').manual_seed(job['source_seed'])
            def uniform(low,high,size=()):return torch.rand(size,device='cuda',generator=rng,dtype=torch.float64)*(high-low)+low
            def choice(values):return values[int(torch.randint(len(values),(),device='cuda',generator=rng))]
            gen=evaluation.get('generalization',{})
            if gen.get('init_base',{}).get('enable'):
                c=gen['init_base'];delta=[float(uniform(-c['x_thresh'],c['x_thresh'])),float(uniform(-c['y_thresh'],c['y_thresh'])),0]
                pose['position']=[v+d for v,d in zip(pose['position'],delta)];generation['base_offset_m']=delta
            if gen.get('init_joint',{}).get('enable'):
                threshold=gen['init_joint']['thresh'];pose_noise=uniform(-threshold,threshold,(14,));generation['arm_noise_radians']=pose_noise.tolist()
            contract=json.loads((ROOT/'audit/render_preflight/source_robot_joint_contract.json').read_text())
            replay=ArticulationReplay(contract,fk);world,q=replay.forward(pose,pose_noise)
            fk=dict(fk,world_transforms_column={k:v.tolist() for k,v in world.items()},q_radians={k:float(v) for k,v in q.items()})
            arm=[float(q[f'idx{base+i}_arm_{side}_joint{i}']) for side,base in [('l',20),('r',60)] for i in range(1,8)]
            waist=[float(q[f'idx0{i}_body_joint{i}']) for i in range(1,6)]
            head=[float(q[f'idx1{i}_head_joint{i}']) for i in range(1,4)]
            ee={};invbase=torch.linalg.inv(world['/genie/arm_base_link'])
            for side,name in [('l','left_arm'),('r','right_arm')]:
                relative=invbase@world[f'/genie/gripper_{side}_center_link'];qq=matrix_quaternion(relative)
                ee[name]=dict(position=relative[:3,3].tolist(),orientation=qq[[1,2,3,0]].tolist())
            states=dict(arm_joint_states=arm,waist_joint_states=waist,head_joint_states=head,gripper_states=[-.785,-.785],end_pose=dict(arm_base_link=ee))
            camera=gen.get('camera',{})
            if camera.get('position',{}).get('enable'):
                thresholds=camera['position']['threshold'];camera_delta={axis:float(uniform(-thresholds.get(axis,0),thresholds.get(axis,0))) for axis in ['x','y','z','roll','pitch','yaw']}
                generation['camera_position_delta']=camera_delta
            if gen.get('lights',{}).get('enable'):
                generation['light_config']={k:choice(gen['lights'][k]) for k in ['intensity','temperature']}
            generation['RNG']='CUDA torch.Generator with publisher distributions'
            generation['source_seed']=job['source_seed']
    x.AddTranslateOp().Set(Gf.Vec3d(*pose['position']));q=pose['quaternion'];x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])))
    if fk:
        if fk['max_loop_anchor_distance_m']>1e-4:raise RuntimeError('source gripper closed-loop anchor residual exceeds 0.1 mm')
        for path,columns in sorted(fk['world_transforms_column'].items(),key=lambda r:r[0].count('/')):
            prim=stage.GetPrimAtPath(path)
            if not prim:raise RuntimeError(('source FK body absent',path))
            parent=UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            world=Gf.Matrix4d(tuple(tuple(columns[j][i] for j in range(4)) for i in range(4)))
            xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble,'v612add_source_FK').Set(world*parent.GetInverse())
    if job:
        with nullcontext():
            gen=evaluation.get('generalization',{})
            if camera_delta:
                rotation=euler_xyz_degrees([camera_delta[k] for k in ['roll','pitch','yaw']])
                for path in gen['camera']['camera_list']:
                    xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));old=tensor([[float(v) for v in row] for row in xf.GetLocalTransformation()]).T
                    old[:3,:3]=rotation[:3,:3]@old[:3,:3];old[:3,3]+=tensor([camera_delta['x'],camera_delta['y'],camera_delta['z']+.01])
                    rows=old.T.tolist();xf.ClearXformOpOrder();xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble,'v612add_source_camera_delta').Set(Gf.Matrix4d(tuple(tuple(row) for row in rows)))
            for p in stage.Traverse():
                if p.GetTypeName() in ['DomeLight','SphereLight','DiskLight','RectLight','DistantLight','CylinderLight'] and generation.get('light_config'):
                    light=UsdLux.LightAPI(p);light.GetIntensityAttr().Set(float(generation['light_config']['intensity']))
                    light.GetEnableColorTemperatureAttr().Set(True);light.GetColorTemperatureAttr().Set(float(generation['light_config']['temperature']))
                if p.IsA(UsdLux.DomeLight) and gen.get('hdr_texture',{}).get('enable'):
                    attr=UsdLux.DomeLight(p).GetTextureFileAttr();v=attr.Get();current=Path(v.resolvedPath)
                    candidates=sorted(str(f) for f in current.parent.glob('*.hdr') if f!=current)
                    selected=choice(candidates);attr.Set(Sdf.AssetPath(selected));generation.setdefault('HDR_choices',[]).append(dict(prim=str(p.GetPath()),source=v.resolvedPath,selected=selected,population=len(candidates)))
            if gen.get('material',{}).get('enable'):
                for p in stage.Traverse():
                    if not p.IsA(UsdGeom.Mesh) or not any(k in str(p.GetPath()) for k in ('objects','Objects')):continue
                    if not any(k in str(p.GetPath()) for k in gen['material'].get('targets',['door','table'])):continue
                    material,_=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
                    if not material:continue
                    bank=sorted(str(v.GetPath()) for v in Usd.PrimRange(material.GetPrim().GetParent()) if v.IsA(UsdShade.Material))
                    if len(bank)>1:
                        selected=choice(bank);UsdShade.MaterialBindingAPI.Apply(p).Bind(UsdShade.Material(stage.GetPrimAtPath(selected)))
                        material_choices.append(dict(mesh=str(p.GetPath()),material=selected,population=bank))
            generation['material_choices']=material_choices
    stage.GetRootLayer().Export(str(root/'source_composition.usda'))
    materials=[];unhandled=[];lights=[]
    for p in stage.Traverse():
        if p.IsA(UsdLux.DomeLight):
            light=UsdLux.DomeLight(p);v=light.GetTextureFileAttr().Get()
            if v and v.resolvedPath:
                light.GetTextureFileAttr().Set(Sdf.AssetPath(v.resolvedPath))
            color=light.GetColorAttr().Get();temperature=light.GetEnableColorTemperatureAttr().Get()
            blackbody=UsdLux.BlackbodyTemperatureAsRgb(light.GetColorTemperatureAttr().Get()) if temperature else Gf.Vec3f(1.)
            gain=[float(a*b*(2**light.GetExposureAttr().Get())) for a,b in zip(color,blackbody)]
            lights.append(dict(path=str(p.GetPath()),type='DomeLight',intensity=light.GetIntensityAttr().Get(),texture=v.resolvedPath if v else None,
                source_color_exposure_temperature_gain=gain,color_temperature_enabled=temperature,color_temperature_K=light.GetColorTemperatureAttr().Get(),
                source_world_transform_rows=[[float(v) for v in row] for row in UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())]))
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdShade.Material):continue
        material=UsdShade.Material(prim)
        shaders=[UsdShade.Shader(c) for c in Usd.PrimRange(prim) if c.IsA(UsdShade.Shader)]
        source=next((s for s in shaders if s.GetInput('diffuse_texture') or s.GetInput('diffuse_color_constant')),None)
        if source is None:
            unhandled.append(str(prim.GetPath()));continue
        values={i.GetBaseName():i.Get() for i in source.GetInputs()}
        shader=UsdShade.Shader.Define(stage,prim.GetPath().AppendChild('v612add_UsdPreviewSurface'))
        shader.CreateIdAttr('UsdPreviewSurface')
        color=values.get('diffuse_color_constant',Gf.Vec3f(.5));rough=values.get('reflection_roughness_constant',.5);metal=values.get('metallic_constant',0.)
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(float(rough));shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(float(metal))
        reader=UsdShade.Shader.Define(stage,prim.GetPath().AppendChild('v612add_st'))
        reader.CreateIdAttr('UsdPrimvarReader_float2');reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
        reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
        textures=[]
        for field,target,output,space in (('diffuse_texture','diffuseColor','rgb','sRGB'),('reflectionroughness_texture','roughness','r','raw'),('metallic_texture','metallic','r','raw')):
            value=values.get(field)
            if not isinstance(value,Sdf.AssetPath) or not value.path:continue
            resolved=value.resolvedPath
            if not resolved or not Path(resolved).is_file():raise RuntimeError(('actual source material texture missing',str(source.GetPath()),field,str(value)))
            texture=UsdShade.Shader.Define(stage,prim.GetPath().AppendChild('v612add_'+field));texture.CreateIdAttr('UsdUVTexture')
            texture.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(resolved))
            texture.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set(space)
            texture.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
            dtype=Sdf.ValueTypeNames.Float3 if output=='rgb' else Sdf.ValueTypeNames.Float
            texture.CreateOutput(output,dtype);shader.GetInput(target).ConnectToSource(texture.ConnectableAPI(),output)
            textures.append(dict(field=field,source_asset=value.path,resolved_exact_source_file=resolved,preview_input=target,channel=output,color_space=space))
        shader.CreateOutput('surface',Sdf.ValueTypeNames.Token);material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
        materials.append(dict(material=str(prim.GetPath()),source_shader=str(source.GetPath()),translation='OmniPBR albedo/roughness/metallic fields to USD Preview Surface',
            source_color=[float(v) for v in color],source_roughness=float(rough),source_metallic=float(metal),textures=textures,
            source_fields=sorted(values),full_MDL_shader_equivalence_asserted=False))
    flattened=stage.Flatten();destination=root/'render_scene.usda';flattened.Export(str(destination))
    cameras=[]
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Camera):continue
        c=UsdGeom.Camera(p)
        cameras.append(dict(path=str(p.GetPath()),focal_length=float(c.GetFocalLengthAttr().Get()),
            horizontal_aperture=float(c.GetHorizontalApertureAttr().Get()),vertical_aperture=float(c.GetVerticalApertureAttr().Get()),
            world_transform_rows=[[float(v) for v in row] for row in UsdGeom.Xformable(p).ComputeLocalToWorldTransform(Usd.TimeCode.Default())],
            clipping_range=[float(v) for v in c.GetClippingRangeAttr().Get()]))
    metadata=dict(status='source_composed_pending_actual_CUDA_image',
        source_scene=str(source_scene),source_background=str(background),source_robot=str(robot),composed_scene=str(destination),
        robot_base_pose=pose,source_mesh_prims=sum(p.IsA(UsdGeom.Mesh) for p in stage.Traverse()),cameras=cameras,
        material_translations=materials,untranslated_materials=unhandled,source_dome_lights=lights,geometry_replaced=False,
        physics_stepped=False,robot_joint_state_admitted=False,source_FK_replay=str(fk_path) if fk else None,
        max_gripper_loop_anchor_residual_m=fk['max_loop_anchor_distance_m'] if fk else None,actual_observation_coverage_added=0,
        job=job,source_evaluation_config=str(config/f'benchmark/config/eval_tasks/{task_name}.json'),
        actual_generalization=generation,kinematic_states=states,renderer_measurement_scope='GPU_CUDA_kinematic_reset',
        created_unix=time.time())
    if job:
        original=json.loads((config/f'benchmark/config/llm_task/{task}/{instance}/instructions.json').read_text())
        prompt=original['instructions'][job['source_problem_index']]['instruction']
        if job['perturbation']=='instructgen':
            language=json.loads((config/'benchmark/config/instruction_perturbation.json').read_text())
            prompt=language[task][str(instance)][job['source_problem_index']]['instruction']
        metadata['actual_prompt']=prompt
    core.document(f'manifest/simulation/render_scenes/{tag}.json' if job else 'manifest/simulation/alternate_renderer_scene_preflight.json',metadata)
    print('actual source scene composed',destination,len(materials),'material translations',len(unhandled),'untranslated materials',flush=True)
