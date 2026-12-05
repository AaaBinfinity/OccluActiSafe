"""在 N12 的 CARLA Python 环境离线采样 OpenDRIVE 行车道表面，无需服务端。"""
import argparse
from pathlib import Path

import numpy as np


def sample_map(xodr, destination):
    import carla

    road_map = carla.Map(xodr.stem, xodr.read_text(encoding="utf-8"))
    points = []
    for waypoint in road_map.generate_waypoints(2.):
        transform = waypoint.transform
        right = transform.get_right_vector()
        center = transform.location
        for fraction in (-.45, 0., .45):
            p = center + right * (fraction * waypoint.lane_width)
            points.append((p.x, -p.y, p.z))
    # 同一车道连接处可能重复。排序也使登记保留点的划分与遍历顺序无关。
    np.save(destination, np.unique(points, axis=0), allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("opendrive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    sample_map(args.opendrive, args.destination)
