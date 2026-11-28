"""Estimate possible contacts from RGB silhouettes and calibrated cameras."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

TABLE_Z = .765  # Official public EEF/table spec.


def calibrated_views(manager, images):
    views = {}
    for name, camera in zip(manager.camera_names[0], manager.cameras[0]):
        if name not in images:
            continue
        rgb = np.asarray(images[name]).squeeze()
        h, w = rgb.shape[:2]
        pos, quat = camera.get_world_pose(camera_axes="usd")
        position = np.asarray(pos).reshape(3)
        orientation = Rotation.from_quat(np.roll(np.asarray(quat).reshape(4), -1)).as_matrix()
        focal_px = w * float(camera.get_focal_length()) / float(camera.get_horizontal_aperture())
        hsv = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (17, 90, 85), (40, 255, 255))
        views[name] = (mask, position, orientation, focal_px)
    return views


def pixels(points, view):
    mask, pos, rotation, focal = view
    h, w = mask.shape
    camera = (points - pos) @ rotation
    depth = -camera[:, 2]
    scale = focal / np.maximum(depth, 1.e-5)
    u = np.rint(w/2 + scale*camera[:, 0]).astype(int)
    v = np.rint(h/2 - scale*camera[:, 1]).astype(int)
    valid = (depth > .015) & (u >= 0) & (v >= 0) & (u < w) & (v < h)
    return u.clip(0, w-1), v.clip(0, h-1), valid


def measure(manager, images):
    views = calibrated_views(manager, images)
    head = views['cam_head']
    mask, pos, rotation, focal = head
    height, width = mask.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    result = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if area < 45 or w < 5 or h < 5:
            continue
        # Backproject a small volume around each visible silhouette. The single
        # view prior is only for upright objects supported by the table.
        uv = np.array([(x+w/2-width/2)/focal, -(y+h/2-height/2)/focal, -1])
        ray = rotation @ uv
        if ray[2] > -.1:
            continue
        distance = (TABLE_Z-pos[2])/ray[2]
        span = w*distance/focal
        mid_z = TABLE_Z + .55*span
        center = pos + ray*((mid_z-pos[2])/ray[2])
        if span > .22:
            continue
        offsets = np.arange(-span, span+.003, .003)
        heights = np.arange(TABLE_Z+.004, TABLE_Z+min(.20,span*2)+.003,.003)
        cloud = np.stack(np.meshgrid(center[0]+offsets, center[1]+offsets, heights, indexing="ij"), -1).reshape(-1,3)
        u,v,ok = pixels(cloud, head)
        cloud = cloud[ok & (labels[v,u] == label)]
        votes = np.zeros(len(cloud), dtype=int)
        contradicted = np.zeros(len(cloud), dtype=bool)
        for name, view in views.items():
            if name == 'cam_head':
                continue
            u,v,visible = pixels(cloud, view)
            hits = view[0][v,u] != 0
            votes += visible & hits
            contradicted |= visible & ~hits
        stereo = cloud[(votes >= 1) & ~contradicted]
        entry = {'head_bbox_px':[int(i) for i in (x,y,w,h)], 'estimated_width_m': round(float(span),3),
                 'single_view_midpoint_if_table_supported': center.round(3).tolist()}
        if len(stereo) >= 40:
            profile = []
            for z in np.arange(np.min(stereo[:,2]),np.max(stereo[:,2]),.008):
                layer = stereo[(stereo[:,2]>=z)&(stereo[:,2]<z+.008)]
                if len(layer)<15:
                    continue
                lo,hi=np.percentile(layer[:,:2],[3,97],axis=0)
                profile.append({'xyz': [*np.round((hi+lo)/2,3), round(float(z+.004),3)],
                                'xy_width':np.round(hi-lo,3).tolist()})
            entry['multiview_slices_bottom_to_top']=profile
        result.append(entry)
    return sorted(result,key=lambda s:s['head_bbox_px'][0])
