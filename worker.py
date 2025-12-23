"""
后台线程：处理耗时操作（加载、预处理、重建）
"""
from PySide6.QtCore import QThread, Signal
import open3d as o3d
import numpy as np
import traceback

from utils import load_xyz_txt
from mesh_processing import (
    preprocess_point_cloud,
    poisson_reconstruction,
    bpa_reconstruction,
    simplify_mesh,
    postprocess_mesh,
    reconstruct_mesh_by_groups
)


class MeshWorker(QThread):
    """后台线程，处理点云加载与网格重建"""
    
    progress = Signal(int, str)    # (百分比, 消息)
    finished = Signal(object)      # (网格对象)
    error = Signal(str)            # (错误信息)
    
    def __init__(self, filepath, params):
        super().__init__()
        self.filepath = filepath
        self.params = params
        self._cancelled = False
    
    def run(self):
        """执行重建流程 - 后台线程"""
        try:
            # 1. 加载点云
            self.progress.emit(5, "加载点云文件...")
            if self._cancelled:
                return
            
            point_cloud_data = None
            if self.filepath.lower().endswith(('.txt', '.xyz')):
                parse_mode = self.params.get('parse_mode', 0)
                point_cloud_data = load_xyz_txt(self.filepath, parse_mode=parse_mode)
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(point_cloud_data['points'])
                if point_cloud_data['colors'] is not None:
                    pcd.colors = o3d.utility.Vector3dVector(point_cloud_data['colors'])
            else:
                pcd = o3d.io.read_point_cloud(self.filepath)
                point_cloud_data = {
                    'points': np.asarray(pcd.points),
                    'colors': np.asarray(pcd.colors) if pcd.has_colors() else None,
                    'groups': None
                }
            
            point_count = len(pcd.points)
            self.progress.emit(10, f"✓ 已加载 {point_count} 个点")
            
            if self._cancelled:
                return
            
            # 2. 预处理
            self.progress.emit(15, "预处理点云...")
            
            # 定义进度回调
            def preprocess_progress(msg):
                if self._cancelled:
                    return
                self.progress.emit(20, f"  {msg}")
            
            pcd_down = preprocess_point_cloud(
                pcd,
                progress_callback=preprocess_progress,
                **self.params['preprocess']
            )
            
            down_count = len(pcd_down.points)
            self.progress.emit(40, f"✓ 预处理完成，剩余 {down_count} 个点")
            
            if self._cancelled:
                return
            
            # 3. 网格重建
            recon_method = self.params.get('reconstruction_method', 'poisson')
            reconstruct_by_groups = self.params.get('reconstruct_by_groups', False)
            
            # 检查是否有分组信息
            has_groups = point_cloud_data.get('groups') is not None
            
            if reconstruct_by_groups and has_groups:
                # 按分组重建
                self.progress.emit(50, "按分组重建网格...")
                groups = point_cloud_data['groups']
                
                def recon_progress(msg):
                    if self._cancelled:
                        return
                    self.progress.emit(55, f"  {msg}")
                
                meshes_dict = reconstruct_mesh_by_groups(
                    pcd,
                    groups,
                    depth=self.params['poisson'].get('depth', 9),
                    scale=self.params['poisson'].get('scale', 1.1),
                    linear_fit=self.params['poisson'].get('linear_fit', False),
                    density_thresh_percentile=self.params['poisson'].get('density_thresh_percentile', 5),
                    progress_callback=recon_progress
                )
                
                # 合并所有分组的网格
                mesh_list = list(meshes_dict.values())
                if len(mesh_list) > 0:
                    mesh = mesh_list[0]
                    for m in mesh_list[1:]:
                        mesh += m
                    self.progress.emit(65, f"✓ 分组重建完成，共 {len(mesh_list)} 个分组，网格包含 {len(mesh.triangles)} 个三角形")
                else:
                    raise Exception("没有成功重建任何分组")
            else:
                # 整体重建
                if recon_method == 'poisson':
                    self.progress.emit(50, "执行 Poisson 表面重建...")
                    self.progress.emit(55, "  初始化八叉树结构...")
                    mesh = poisson_reconstruction(
                        pcd_down,
                        **self.params['poisson']
                    )
                    self.progress.emit(65, f"✓ Poisson重建完成，网格包含 {len(mesh.triangles)} 个三角形")
                else:  # bpa
                    self.progress.emit(50, "执行 BPA 表面重建...")
                    self.progress.emit(55, "  初始化球枢轴算法...")
                    mesh = bpa_reconstruction(
                        pcd_down,
                        **self.params['bpa']
                    )
                    self.progress.emit(65, f"✓ BPA重建完成，网格包含 {len(mesh.triangles)} 个三角形")
            
            if self._cancelled:
                return
            
            # 4. 网格后处理
            self.progress.emit(70, "网格后处理...")
            self.progress.emit(72, "  计算顶点法线...")
            post_params = self.params.get('postprocess', {})
            remove_small_components = post_params.get('remove_small_components', True)
            mesh = postprocess_mesh(mesh, remove_small_components=remove_small_components)
            self.progress.emit(75, f"✓ 后处理完成，网格包含 {len(mesh.vertices)} 个顶点")
            
            if self._cancelled:
                return
            
            # 5. 网格简化（可选）
            if self.params.get('simplify', {}).get('enabled', False):
                self.progress.emit(80, "简化网格...")
                target_triangles = self.params['simplify'].get('target_triangles', 50000)
                self.progress.emit(82, f"  目标三角形数: {target_triangles}...")
                mesh = simplify_mesh(mesh, target_triangles)
                self.progress.emit(90, f"✓ 简化完成，网格包含 {len(mesh.triangles)} 个三角形")
            else:
                self.progress.emit(90, "✓ 跳过网格简化")
            
            if self._cancelled:
                return
            
            self.progress.emit(100, "✓ 重建完成！")
            
            # 返回包含点云数据和网格的结果
            result = {
                'mesh': mesh,
                'point_cloud_data': point_cloud_data
            }
            self.finished.emit(result)
            
        except Exception as e:
            error_msg = f"{str(e)}\n\n{traceback.format_exc()}"
            self.error.emit(error_msg)
    
    def cancel(self):
        """取消操作"""
        self._cancelled = True
