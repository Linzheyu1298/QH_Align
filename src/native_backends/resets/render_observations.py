#!/usr/bin/env python3
"""Render pinned scenes on one CUDA device."""
import argparse
import faulthandler
import json
import os
from pathlib import Path
import sys
import time
from . import storage as core
from .storage import CACHE, ROOT



def main(args):
    faulthandler.enable()
    for name,relative in [('BLENDER_USER_CONFIG','config'),('BLENDER_USER_DATAFILES','datafiles'),('BLENDER_USER_SCRIPTS','scripts'),('XDG_CACHE_HOME','cache'),('CUDA_CACHE_PATH','cuda_cache')]:
        p=CACHE/'renderer_runtime'/relative;p.mkdir(parents=True,exist_ok=True);os.environ[name]=str(p)
    camera_config=json.loads((CACHE/'code/genie_sim/source/geniesim_benchmark/src/geniesim_benchmark/app/robot_cfg/G2_omnipicker.json').read_text())['camera']
    gpu=0
    import bpy
    from mathutils import Matrix
    for job_index in args.indices:
        receipt=ROOT/f'audit/rendered_observations/job_{job_index:03d}.json'
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old.get('status')=='all_three_source_cameras_rendered' and all(Path(p['image']).is_file() for p in old['cameras']):continue
        definition=json.loads((ROOT/f'manifest/simulation/render_scenes/job_{job_index:03d}.json').read_text());job=definition['job']
        started=time.time();bpy.ops.wm.read_factory_settings(use_empty=True)
        # Factory reset invalidates prior RNA device handles.
        prefs=bpy.context.preferences.addons['cycles'].preferences;prefs.compute_device_type='CUDA';prefs.get_devices()
        devices=[d for d in prefs.devices if d.type=='CUDA']
        if len(devices)!=1:raise RuntimeError(('renderer CUDA isolation mismatch',[(d.name,d.id) for d in devices]))
        for d in prefs.devices:d.use=d==devices[0]
        device_id=str(devices[0].id)
        bpy.ops.wm.usd_import(filepath=definition['composed_scene'],import_cameras=False,import_lights=True,import_materials=True,
            import_usd_preview=True,create_world_material=True,validate_meshes=True,import_textures_mode='IMPORT_COPY',
            import_textures_dir=str(CACHE/'renderer_runtime/texture_sdk_cache'))
        scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='GPU';scene.cycles.samples=256
        scene.cycles.use_denoising=False;scene.cycles.seed=job['source_seed'];scene.render.film_transparent=False
        scene.view_settings.view_transform='Standard';scene.view_settings.look='None';scene.view_settings.exposure=-10
        if definition.get('source_dome_lights'):
            dome=definition['source_dome_lights'][0];world=bpy.data.worlds.new('v612add_exact_source_HDR');world.use_nodes=True;scene.world=world
            nodes=world.node_tree.nodes;nodes.clear();tex=nodes.new('ShaderNodeTexEnvironment');tex.image=bpy.data.images.load(dome['texture'],check_existing=True)
            bg=nodes.new('ShaderNodeBackground');bg.inputs['Strength'].default_value=dome['intensity'];out=nodes.new('ShaderNodeOutputWorld')
            gain=dome.get('source_color_exposure_temperature_gain',[1.,1.,1.]);multiply=nodes.new('ShaderNodeMixRGB');multiply.blend_type='MULTIPLY'
            multiply.inputs[0].default_value=1.;multiply.inputs[2].default_value=(*gain,1.)
            world.node_tree.links.new(tex.outputs['Color'],multiply.inputs[1]);world.node_tree.links.new(multiply.outputs[0],bg.inputs['Color']);world.node_tree.links.new(bg.outputs[0],out.inputs[0])
        data=bpy.data.cameras.new('actual_source_camera');camera=bpy.data.objects.new('actual_source_camera',data);scene.collection.objects.link(camera)
        scene.camera=camera;data.type='PERSP';data.sensor_fit='HORIZONTAL';cameras=[]
        outroot=CACHE/f'rendered_frames/job_{job_index:03d}';outroot.mkdir(parents=True,exist_ok=True)
        for name,path in [('head','/genie/head_link3/head_front_Camera'),('hand_left','/genie/gripper_l_base_link/Left_Camera'),('hand_right','/genie/gripper_r_base_link/Right_Camera')]:
            c=next(c for c in definition['cameras'] if c['path']==path);w,h=camera_config[path][:2]
            data.lens=c['focal_length'];data.sensor_width=c['horizontal_aperture'];data.sensor_height=c['vertical_aperture']
            data.clip_start=c['clipping_range'][0];data.clip_end=min(c['clipping_range'][1],10000.)
            matrix=c['world_transform_rows'];camera.matrix_world=Matrix(tuple(tuple(matrix[j][i] for j in range(4)) for i in range(4)))
            scene.render.resolution_x=w;scene.render.resolution_y=h;scene.render.resolution_percentage=100
            scene.render.pixel_aspect_x=1.;scene.render.pixel_aspect_y=(w/c['horizontal_aperture'])/(h/c['vertical_aperture'])
            image=outroot/f'{name}.png';scene.render.image_settings.file_format='PNG';scene.render.filepath=str(image)
            core.document(f'progress/scene_renderer_GPU{gpu}.json',dict(status='actual_camera_render',job_index=job_index,
                task=job['task_name'],perturbation=job['perturbation'],panel=job['panel_id'],camera=name,source_device=device_id,updated_unix=time.time()))
            bpy.ops.render.render(write_still=True)
            if not image.is_file():raise RuntimeError('actual source camera image absent')
            cameras.append(dict(name=name,path=path,image=str(image),width=w,height=h,bytes=image.stat().st_size,source_camera_contract=c))
        core.document(receipt,dict(status='all_three_source_cameras_rendered',job=job,job_index=job_index,cameras=cameras,
            source_scene_metadata=f'manifest/simulation/render_scenes/job_{job_index:03d}.json',
            renderer='Blender Cycles CUDA',renderer_version=bpy.app.version_string,selected_CUDA_device=device_id,GPU=gpu,
            CPU_render_device_enabled=any(d.use for d in prefs.devices if d.type=='CPU'),
            samples=256,denoising=False,view_transform='Standard',exposure=-10,source_geometry_replaced=False,
            USD_import_validate_meshes=True,physics_stepped=False,observation_phase='configured kinematic reset before policy execution',
            seconds=time.time()-started,completed_unix=time.time()))
        print('completed three actual source cameras',job_index,job['task_name'],job['perturbation'],flush=True)
