"""
点云加载线程：在后台加载点云文件，显示进度
"""
from PySide6.QtCore import QThread, Signal
import open3d as o3d
import numpy as np
import traceback

from utils import load_xyz_txt


class PointCloudLoader(QThread):
    """后台线程，加载点云文件"""
    
    progress = Signal(int, str)    # (百分比, 消息)
    finished = Signal(object)      # (点云数据字典)
    error = Signal(str)            # (错误信息)
    
    def __init__(self, filepath, parse_mode=0):
        super().__init__()
        self.filepath = filepath
        self.parse_mode = parse_mode
        self._cancelled = False
    
    def run(self):
        """执行加载流程"""
        try:
            self.progress.emit(10, "正在读取文件...")
            
            if self._cancelled:
                return
            
            # 加载点云
            if self.filepath.lower().endswith(('.txt', '.xyz')):
                self.progress.emit(30, "解析TXT格式...")
                point_cloud_data = load_xyz_txt(self.filepath, parse_mode=self.parse_mode)
            else:
                self.progress.emit(30, "使用Open3D加载...")
                pcd = o3d.io.read_point_cloud(self.filepath)
                point_cloud_data = {
                    'points': np.asarray(pcd.points),
                    'colors': np.asarray(pcd.colors) if pcd.has_colors() else None,
                    'groups': None
                }
            
            if self._cancelled:
                return
            
            self.progress.emit(70, "处理点云数据...")
            
            # 计算点云统计信息
            points = point_cloud_data['points']
            point_count = len(points)
            
            if point_count == 0:
                raise RuntimeError("点云文件中没有有效的点")
            
            # 计算包围盒
            min_bounds = np.min(points, axis=0)
            max_bounds = np.max(points, axis=0)
            
            self.progress.emit(85, f"已加载 {point_count} 个点...")
            
            if self._cancelled:
                return
            
            # 添加统计信息到结果
            point_cloud_data['stats'] = {
                'point_count': point_count,
                'min_bounds': min_bounds,
                'max_bounds': max_bounds,
                'center': (min_bounds + max_bounds) / 2.0
            }
            
            if point_cloud_data['groups'] is not None:
                unique_groups = np.unique(point_cloud_data['groups'])
                point_cloud_data['stats']['group_count'] = len(unique_groups)
                point_cloud_data['stats']['groups'] = sorted(unique_groups.tolist())
            
            self.progress.emit(100, "加载完成！")
            self.finished.emit(point_cloud_data)
            
        except Exception as e:
            error_msg = f"{str(e)}\n\n{traceback.format_exc()}"
            self.error.emit(error_msg)
    
    def cancel(self):
        """取消操作"""
        self._cancelled = True
