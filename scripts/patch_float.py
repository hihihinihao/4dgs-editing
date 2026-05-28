"""Fix float->tensor in get_timed_xyz"""
import sys
path = sys.argv[1]
with open(path, 'r') as f:
    content = f.read()

old = """    def get_timed_xyz(self, time=None):
        \"\"\"返回时序偏移后的位置; 当 time=None 时返回基础位置\"\"\"
        if time is None:
            return self._xyz
        offset = self.time_offset_network(self._xyz, time)
        return self._xyz + offset"""

new = """    def get_timed_xyz(self, time=None):
        \"\"\"返回时序偏移后的位置; 当 time=None 时返回基础位置\"\"\"
        if time is None:
            return self._xyz
        if isinstance(time, (float, int)):
            time = torch.tensor(time, device=self._xyz.device, dtype=torch.float32)
        offset = self.time_offset_network(self._xyz, time)
        return self._xyz + offset"""

assert old in content, 'get_timed_xyz not found!'
content = content.replace(old, new, 1)
with open(path, 'w') as f:
    f.write(content)
print('Fixed float->tensor in get_timed_xyz')
