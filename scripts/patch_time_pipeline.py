"""Patch camera pipeline to support time field"""
import sys

# === 1. dataset_readers.py: add time to CameraInfo ===
path = '/root/w/gaussian-splatting/scene/dataset_readers.py'
with open(path, 'r') as f:
    content = f.read()

old = 'class CameraInfo(NamedTuple):\n    uid: int\n    R: np.array\n    T: np.array\n    FovY: np.array\n    FovX: np.array\n    depth_params: dict\n    image_path: str\n    image_name: str\n    depth_path: str\n    width: int\n    height: int\n    is_test: bool'
new = 'class CameraInfo(NamedTuple):\n    uid: int\n    R: np.array\n    T: np.array\n    FovY: np.array\n    FovX: np.array\n    depth_params: dict\n    image_path: str\n    image_name: str\n    depth_path: str\n    width: int\n    height: int\n    is_test: bool\n    time: float'
assert old in content, 'CameraInfo not found!'
content = content.replace(old, new, 1)
print('CameraInfo time field: OK')

# In readCamerasFromTransforms, extract time from frame
old2 = '            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX,\n                            image_path=image_path, image_name=image_name,\n                            width=image.size[0], height=image.size[1], depth_path=depth_path, depth_params=None, is_test=is_test))'
new2 = '            cam_time = frame.get("time", 0.0)\n            cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX,\n                            image_path=image_path, image_name=image_name,\n                            width=image.size[0], height=image.size[1], depth_path=depth_path, depth_params=None, is_test=is_test, time=cam_time))'
if old2 not in content:
    print('WARNING: could not find readCamerasFromTransforms exact match, trying flexible match...')
    # Find the line with CameraInfo append
    lines = content.split('\n')
    for i, line in enumerate(lines):
        if 'cam_infos.append(CameraInfo(uid=idx, R=R, T=T' in line:
            print(f'  found at line {i+1}')
            # Replace this and next lines
            indent = line[:len(line) - len(line.lstrip())]
            lines[i] = f'{indent}cam_time = frame.get("time", 0.0)'
            lines[i+1] = f'{indent}cam_infos.append(CameraInfo(uid=idx, R=R, T=T, FovY=FovY, FovX=FovX,'
            lines[i+2] = f'{indent}                image_path=image_path, image_name=image_name,'
            lines[i+3] = f'{indent}                width=image.size[0], height=image.size[1], depth_path=depth_path, depth_params=None, is_test=is_test, time=cam_time))'
            content = '\n'.join(lines)
            print('readCamerasFromTransforms: OK')
            break
else:
    content = content.replace(old2, new2, 1)
    print('readCamerasFromTransforms: OK')

with open(path, 'w') as f:
    f.write(content)


# === 2. cameras.py: add time param ===
path2 = '/root/w/gaussian-splatting/scene/cameras.py'
with open(path2, 'r') as f:
    content2 = f.read()

old3 = 'class Camera(nn.Module):\n    def __init__(self, resolution, colmap_id, R, T, FoVx, FoVy, depth_params, image, invdepthmap,\n                 image_name, uid,\n                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda",\n                 train_test_exp = False, is_test_dataset = False, is_test_view = False\n                 ):'
new3 = 'class Camera(nn.Module):\n    def __init__(self, resolution, colmap_id, R, T, FoVx, FoVy, depth_params, image, invdepthmap,\n                 image_name, uid, time=0.0,\n                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0, data_device = "cuda",\n                 train_test_exp = False, is_test_dataset = False, is_test_view = False\n                 ):'
assert old3 in content2, 'Camera.__init__ not found!'
content2 = content2.replace(old3, new3, 1)
print('Camera.__init__ time param: OK')

# Add self.time after self.image_name
old4 = '        self.image_name = image_name\n\n        try:'
new4 = '        self.image_name = image_name\n        self.time = time\n\n        try:'
assert old4 in content2, 'self.image_name not found!'
content2 = content2.replace(old4, new4, 1)
print('Camera self.time: OK')

with open(path2, 'w') as f:
    f.write(content2)


# === 3. camera_utils.py: pass time from cam_info ===
path3 = '/root/w/gaussian-splatting/utils/camera_utils.py'
with open(path3, 'r') as f:
    content3 = f.read()

old5 = "    return Camera(resolution, colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, \n                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, depth_params=cam_info.depth_params,\n                  image=image, invdepthmap=invdepthmap,\n                  image_name=cam_info.image_name, uid=id, data_device=args.data_device,\n                  train_test_exp=args.train_test_exp, is_test_dataset=is_test_dataset, is_test_view=cam_info.is_test)"
new5 = "    return Camera(resolution, colmap_id=cam_info.uid, R=cam_info.R, T=cam_info.T, \n                  FoVx=cam_info.FovX, FoVy=cam_info.FovY, depth_params=cam_info.depth_params,\n                  image=image, invdepthmap=invdepthmap,\n                  image_name=cam_info.image_name, uid=id, time=cam_info.time, data_device=args.data_device,\n                  train_test_exp=args.train_test_exp, is_test_dataset=is_test_dataset, is_test_view=cam_info.is_test)"
assert old5 in content3, 'loadCam return not found!'
content3 = content3.replace(old5, new5, 1)
print('loadCam time pass: OK')

with open(path3, 'w') as f:
    f.write(content3)


print('\nAll patches applied!')
