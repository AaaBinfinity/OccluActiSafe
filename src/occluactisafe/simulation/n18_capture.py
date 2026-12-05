"""采集 Town05_Opt 开发 RGB/采集时光学位姿，实例掩码与同步 actor 足迹单独封存。"""
from contextlib import ExitStack
import hashlib
import json
import math

import numpy as np

from occluactisafe.data.adapters.carla import extract_visible_instances
from .n14_images import save_rgb_frame
from .runner import SynchronousRunner
from .sensors import FrameBuffer

MAP = "Town05_Opt"
WIDTH, HEIGHT = 1920, 1080
K = [[960., 0., 960.], [0., 960., 540.], [0., 0., 1.]]
SCENES = (("近车远行人", 14., 30.), ("远车近行人", 30., 14.))
INDEPENDENT_SCENES = (
    ("新路段甲_近车远行人", 16., 32., "vehicle.tesla.model3", "walker.pedestrian.0004"),
    ("新路段乙_远车近行人", 32., 16., "vehicle.mini.cooper_s", "walker.pedestrian.0007"),
)
FRAMES = 8
EGO_METERS_PER_SAMPLE = .35


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def optical_metadata(image, snapshot):
    if image.frame != snapshot.frame or abs(image.timestamp - snapshot.timestamp.elapsed_seconds) > 1e-5:
        raise ValueError("图像与 CARLA 快照不在同一采集时刻")
    return {"frame": image.frame, "capture_s": image.timestamp, "width": image.width, "height": image.height,
            "K": K, "source": "carla.SensorData.transform", "camera_to_carla_world": image.transform.get_matrix()}


def verify_view_motion(frames):
    evidence = {}
    for side in ("车端","路侧"):
        positions = [np.asarray(row["camera_to_carla_world"])[:2,3] for row in frames if row["side"]==side]
        if len(positions) != FRAMES:
            raise ValueError("双侧采样帧数不符")
        displacements = np.linalg.norm(np.diff(positions,axis=0),axis=1)
        expected = EGO_METERS_PER_SAMPLE if side == "车端" else 0.
        evidence[side] = {"step_displacements_m":displacements.tolist(),"expected_step_m":expected,
                         "end_to_end_m":float(np.linalg.norm(positions[-1]-positions[0]))}
        tolerance = .03 if side == "车端" else .001
        if not np.allclose(displacements,expected,atol=tolerance,rtol=0.):
            raise ValueError(f"{side}实际曝光位姿增量不满足采集契约：{evidence[side]}")
    return evidence


def footprint(carla, actor, snapshot):
    member = snapshot.find(actor.id)
    if member is None:
        raise ValueError("采集快照缺目标")
    pose = member.get_transform()
    box = actor.bounding_box
    local = carla.Transform(box.location, box.rotation)
    points = []
    for sx, sy in ((-1,-1),(1,-1),(1,1),(-1,1)):
        point = carla.Location(x=sx*box.extent.x, y=sy*box.extent.y, z=-box.extent.z)
        p = pose.transform(local.transform(point))
        points.append([p.x, -p.y, p.z])
    return {"corners_project_xyz_m": points, "center_project_xyz_m": np.mean(points, axis=0).tolist()}


def route_identity(wp):
    pose = wp.transform
    return {"road_id":wp.road_id, "lane_id":wp.lane_id, "start_carla_xy_m":[pose.location.x,pose.location.y],
            "carla_heading_deg":pose.rotation.yaw}


def independent_route(candidate, previous):
    for other in previous:
        separation = math.dist(candidate["start_carla_xy_m"],other["start_carla_xy_m"])
        heading = abs((candidate["carla_heading_deg"]-other["carla_heading_deg"]+180.)%360.-180.)
        if candidate["road_id"] == other["road_id"] or separation < 70. or heading < 60.:
            return False
    return True


def straight_route(road, *, previous=(), distances=(8.,14.,22.,30.,38.)):
    """出生点按地图位置固定排序，只按道路几何筛选不经过交叉口的近直线路段。"""
    spawns = sorted(road.get_spawn_points(), key=lambda t:(t.location.x,t.location.y,t.location.z))
    for spawn in spawns:
        start = road.get_waypoint(spawn.location)
        if start.is_junction or not independent_route(route_identity(start), previous):
            continue
        route = {0.:start}
        for distance in distances:
            options = start.next(distance)
            if len(options) != 1 or options[0].is_junction:
                break
            wp = options[0]
            heading = (wp.transform.rotation.yaw-start.transform.rotation.yaw+180.)%360.-180.
            if (abs(heading) > 4. or wp.road_id != start.road_id or wp.lane_id != start.lane_id
                    or abs(wp.transform.location.z-start.transform.location.z) > .5):
                break
            route[distance] = wp
        if 38. in route:
            return spawn, route
    raise RuntimeError("开发地图未找到满足事前几何条件的路段")


def _scene(carla, world, client, port, root, selection, name, car_distance, person_distance,
           car_model="vehicle.audi.a2", person_model="walker.pedestrian.0001"):
    base = root/name
    online, truth = base/"观测输入", base/"离线真值"
    online.mkdir(parents=True)
    truth.mkdir()
    episode = root.name + "-" + name
    def reconnect(timeout):
        c = carla.Client("127.0.0.1", port)
        c.set_timeout(timeout)
        return c
    def transform(wp, lateral, up):
        pose = wp.transform
        loc = pose.location + pose.get_right_vector()*lateral
        loc.z += up
        return carla.Transform(loc, pose.rotation)
    with ExitStack() as stack:
        runner = stack.enter_context(SynchronousRunner(world, run_id=episode, episode_id=episode,
            generation=0, clock_domain=episode, cleanup_path=base/"清理报告.json", reconnect=reconnect,
            destroy_command=carla.command.DestroyActor, prepare_cleanup=client.set_timeout))
        def spawn(model, pose, *, parent=None, attributes=None):
            bp = world.get_blueprint_library().find(model)
            for key,value in {"role_name":"oas:"+episode, **(attributes or {})}.items():
                bp.set_attribute(key,str(value))
            actor = world.spawn_actor(bp, pose, attach_to=parent)
            runner.register_owned(actor)
            return actor
        road = world.get_map()
        ego_pose, route = selection
        ego = spawn("vehicle.audi.a2", ego_pose)
        car = spawn(car_model, transform(route[car_distance],0.,.35))
        person = spawn(person_model,transform(route[person_distance],-2.8,1.))
        car.apply_control(carla.VehicleControl(brake=1.))
        ego.apply_control(carla.VehicleControl(brake=1.))
        catalogs = [{"actor_id":actor.id,"track_id":str(actor.id),"category":category,"blueprint_id":actor.type_id}
                    for actor,category in ((car,"vehicle"),(person,"pedestrian"))]
        base_wp = route[0.]
        roadside = transform(base_wp, 4.5, 4.5)
        roadside.rotation = carla.Rotation(yaw=base_wp.transform.rotation.yaw-10.,pitch=-10.)
        views = {"车端":(carla.Transform(carla.Location(x=1.5,z=1.6)),ego),
                 "路侧":(roadside,None)}
        buffers = {}
        for side,(pose,parent) in views.items():
            for channel,model in (("rgb","sensor.camera.rgb"),("mask","sensor.camera.instance_segmentation")):
                buffer = FrameBuffer(capacity=12)
                buffers[side,channel] = buffer
                stack.callback(buffer.close)
                sensor = spawn(model,pose,parent=parent,attributes={"image_size_x":WIDTH,"image_size_y":HEIGHT,
                               "fov":90,"sensor_tick":.05})
                sensor.listen(lambda image,b=buffer:b.put(image.frame,image))
        for _ in range(16):
            world.tick()
        # 地图采样在观测前构建。局部路段的几何只按地图与预登记传感器视域截取。
        controls, waypoints = [], []
        for wp in road.generate_waypoints(1.):
            if (wp.road_id != base_wp.road_id or wp.lane_type != carla.LaneType.Driving
                    or wp.transform.location.distance(base_wp.transform.location) > 55.):
                continue
            center = wp.transform.location
            tangent = wp.transform.get_forward_vector()
            norm = math.hypot(tangent.x,tangent.y)
            if norm < 1e-8:
                raise ValueError("静态车道缺有效水平切向")
            waypoints.append([center.x, -center.y, tangent.x/norm, -tangent.y/norm])
            for lateral in (-.45,0.,.45):
                p = wp.transform.location + wp.transform.get_right_vector()*(lateral*wp.lane_width)
                controls.append([p.x,-p.y,p.z])
        write_json(online/"本地道路静态标定点.json",controls)
        write_json(online/"本地静态车道方向.json", {
            "source":"CARLA OpenDRIVE driving lanes, sampled at 1 m", "coordinate_frame":"project-right-handed",
            "columns":["x_m","y_m","unit_dx","unit_dy"], "road_waypoints":sorted(waypoints)})
        rgb_index, truth_index = [], []
        # 附着相机走显式的地图内采样轨迹，使每帧不同位姿可核验。此采集不测动力学或控制。
        anchor = ego.get_transform()
        forward = anchor.get_forward_vector()
        ego.set_simulate_physics(False)
        for i in range(FRAMES):
            pose = carla.Transform(anchor.location + forward*(i*EGO_METERS_PER_SAMPLE), anchor.rotation)
            ego.set_transform(pose)
            world.tick()
            fid = world.tick()
            snap = world.get_snapshot()
            if snap.frame != fid:
                raise RuntimeError("服务端同步帧变更")
            footprints = {str(actor.id):footprint(carla,actor,snap) for actor in (car,person)}
            for side in views:
                items = [buffers[side,key].get(fid,5.) for key in ("rgb","mask")]
                if not all(item["valid"] for item in items):
                    raise RuntimeError("RGB/掩码同步帧缺失")
                rgb, mask = (item["value"] for item in items)
                sample = optical_metadata(rgb,snap)
                mask_meta = optical_metadata(mask,snap)
                if not np.allclose(sample["camera_to_carla_world"],mask_meta["camera_to_carla_world"],atol=1e-6,rtol=0):
                    raise RuntimeError("RGB和实例相机采集位姿不一致")
                stem = f"{side}_第{i+1:02}帧"
                rgb_file, mask_file = online/(stem+"_原图.png"), truth/(stem+"_实例.png")
                rgb_sha = save_rgb_frame(rgb,rgb_file)["sha256"]
                mask_sha = save_rgb_frame(mask,mask_file)["sha256"]
                raw = np.frombuffer(mask.raw_data,np.uint8).reshape(HEIGHT,WIDTH,4)
                label = extract_visible_instances(raw[:,:,:3][:,:,::-1],catalogs,frame_id=fid,episode_id=episode,
                                source_time_s=rgb.timestamp,rgb_path=rgb_file.name,instance_path=mask_file.name)
                rgb_index.append(dict(side=side,rgb=rgb_file.name,rgb_sha256=rgb_sha,**sample))
                truth_index.append(dict(side=side,frame=fid,capture_s=mask.timestamp,
                    instance=mask_file.name,instance_sha256=mask_sha,labels=label["labels"],
                    hidden=label["hidden_actor_review"],footprints=footprints))
        write_json(online/"同步RGB与采集位姿.json",rgb_index)
        write_json(truth/"独立逐帧足迹与可见像素.json",truth_index)
        motion = verify_view_motion(rgb_index)
    return {"scene":name,"episode_id":episode,"view_frames":len(rgb_index),
            "target_setup_m":{"vehicle":car_distance,"pedestrian":person_distance},
            "target_blueprints":[car_model,person_model],"map_route":route_identity(base_wp),
            "motion_mode":"prescribed_map_pose_for_camera_sampling", "sensor_motion":motion}


def capture(port, root, *, independent=False):
    import carla
    client = carla.Client("127.0.0.1",port)
    client.set_timeout(45.)
    if client.get_server_version() != "0.9.16" or client.get_client_version() != "0.9.16":
        raise RuntimeError("附加采集要求本机 CARLA 0.9.16")
    world = client.get_world()
    if world.get_map().name.rsplit("/",1)[-1] != MAP:
        world = client.load_world(MAP)
    if world.get_map().name.rsplit("/",1)[-1] != MAP:
        raise RuntimeError("开发地图未加载")
    original = world.get_weather()
    proof = {"map":MAP,"role":"model_val","opendrive_sha256":hashlib.sha256(
             world.get_map().to_opendrive().encode()).hexdigest(),"scenes":[],"version":"0.9.16"}
    try:
        world.set_weather(carla.WeatherParameters.CloudyNoon)
        road = world.get_map()
        baseline = straight_route(road)
        excluded = [route_identity(baseline[1][0.])]
        layout = []
        scenes = INDEPENDENT_SCENES if independent else SCENES
        for scene in scenes:
            selection = straight_route(road,previous=excluded,distances=(8.,16.,22.,32.,38.)) if independent else baseline
            layout.append(selection)
            excluded.append(route_identity(selection[1][0.]))
        preregister = {"mode":"independent_development" if independent else "development",
                       "original_route":excluded[0],"roles_and_blueprints":scenes,
                       "scenes":[dict(name=s[0],**route_identity(r[1][0.])) for s,r in zip(scenes,layout)],
                       "selection_inputs":"static map and sorted spawn poses only"}
        write_json(root/"采集前布局登记.json",preregister)
        proof["mode"] = preregister["mode"]
        for scene,selection in zip(scenes,layout):
            client.set_timeout(45.)
            proof["scenes"].append(_scene(carla, world, client, port, root, selection, *scene))
        proof["status"] = "completed"
    except BaseException as error:
        proof.update(status="failed",reason=repr(error))
        raise
    finally:
        try:
            client.set_timeout(2.)
            world.set_weather(original)
            proof["weather_restored"] = True
        finally:
            write_json(root/"开发地图补采清单.json",proof)
