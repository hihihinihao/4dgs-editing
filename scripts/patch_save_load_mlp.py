"""Add save/load methods for time_offset_network + update Scene"""
import sys
path = sys.argv[1]
with open(path, 'r') as f:
    content = f.read()

# 1. Add save_time_offset / load_time_offset before save_ply
old = """    def save_ply(self, path):"""
new = """    def save_time_offset(self, path):
        \"\"\"保存时序偏移网络权重\"\"\"
        torch.save(self.time_offset_network.state_dict(), path)

    def load_time_offset(self, path):
        \"\"\"加载时序偏移网络权重\"\"\"
        if os.path.exists(path):
            self.time_offset_network.load_state_dict(torch.load(path))
            print(f"Loaded time offset network from {path}")
        else:
            print(f"Warning: time offset file not found at {path}")

    def save_ply(self, path):"""

if old in content:
    content = content.replace(old, new, 1)
    print("save_time_offset/load_time_offset: OK")
else:
    print("save_ply not found!")

with open(path, 'w') as f:
    f.write(content)

# 2. Update Scene.save() - needs a different file
scene_path = sys.argv[2]
with open(scene_path, 'r') as f:
    scene_content = f.read()

# Add time_offset saving after point_cloud_path save
old_scene = """    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))"""

new_scene = """    def save(self, iteration):
        point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
        self.gaussians.save_time_offset(os.path.join(point_cloud_path, "time_offset.pth"))"""

if old_scene in scene_content:
    scene_content = scene_content.replace(old_scene, new_scene, 1)
    print("Scene.save: OK")
else:
    print("Scene.save not found!")

# Also add mlp loading after ply loading in Scene.__init__
old_scene2 = """        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"), args.train_test_exp)
        else:"""

new_scene2 = """        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"), args.train_test_exp)
            self.gaussians.load_time_offset(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "time_offset.pth"))
        else:"""

if old_scene2 in scene_content:
    scene_content = scene_content.replace(old_scene2, new_scene2, 1)
    print("Scene.load_time_offset: OK")
else:
    print("Scene.load not found!")

with open(scene_path, 'w') as f:
    f.write(scene_content)

print("All patches applied!")
