"""
核心算法：点云预处理、网格重建、后处理
优化版本：添加进度回调和性能优化
"""
import open3d as o3d
import numpy as np


def preprocess_point_cloud(pcd, voxel_size=0.01, nb_neighbors=20, std_ratio=2.0, progress_callback=None):
    """
    点云预处理：下采样 + 去噪 + 法线估计
    
    Args:
        pcd: Open3D PointCloud 对象
        voxel_size: 体素大小（下采样）
        nb_neighbors: 统计去噪的邻域点数
        std_ratio: 统计去噪的标准差倍数
        progress_callback: 进度回调函数 (message: str) -> None
    
    Returns:
        预处理后的点云（已估计法线）
    """
    if progress_callback:
        progress_callback("执行下采样...")
    
    # 下采样
    pcd_down = pcd.voxel_down_sample(voxel_size)
    
    if progress_callback:
        progress_callback(f"下采样完成，剩余 {len(pcd_down.points)} 个点")
    
    # 统计离群移除
    try:
        if progress_callback:
            progress_callback("执行去噪...")
        
        cl, ind = pcd_down.remove_statistical_outlier(
            nb_neighbors=nb_neighbors, 
            std_ratio=std_ratio
        )
        # 确保索引有效，过滤掉超出范围或为负的索引
        ind = np.asarray(ind)
        valid_mask = (ind >= 0) & (ind < len(pcd_down.points))
        valid_indices = ind[valid_mask]
        if len(valid_indices) > 0:
            # 转成 Python list，避免类型转换问题
            pcd_down = pcd_down.select_by_index(valid_indices.tolist())
        
        if progress_callback:
            progress_callback(f"去噪完成，剩余 {len(pcd_down.points)} 个点")
    except Exception as e:
        print(f"警告：去噪过程出错: {e}，跳过去噪步骤")
        if progress_callback:
            progress_callback(f"去噪失败，跳过此步骤")
    
    # 法线估计
    if progress_callback:
        progress_callback("估计法线...")
    
    radius = voxel_size * 2.5
    pcd_down.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=radius, 
            max_nn=30
        )
    )
    pcd_down.normalize_normals()
    
    if progress_callback:
        progress_callback("法线估计完成")
    
    return pcd_down


def poisson_reconstruction(pcd, depth=9, scale=1.1, linear_fit=False, density_thresh_percentile=5):
    """
    Poisson 表面重建
    
    Args:
        pcd: 预处理后的点云（需要法线）
        depth: 八叉树深度（6-12，越大越精细但越慢）
        scale: 重建网格的缩放因子
        linear_fit: 是否使用线性拟合
        density_thresh_percentile: 密度阈值百分位数（用于过滤低密度区域）
    
    Returns:
        重建后的三角网格
    """
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=depth,
        scale=scale,
        linear_fit=linear_fit
    )
    
    # 利用密度过滤低密度区域（边界噪点）
    densities = np.asarray(densities)
    thresh = np.percentile(densities, density_thresh_percentile)
    vertices_to_remove = densities < thresh
    mesh.remove_vertices_by_mask(vertices_to_remove)
    
    return mesh


def bpa_reconstruction(pcd, radii=None):
    """
    Ball Pivoting Algorithm (BPA) 表面重建
    
    Args:
        pcd: 预处理后的点云（需要法线）
        radii: 球半径列表，例如 [0.005, 0.01, 0.02]
    
    Returns:
        重建后的三角网格
    """
    if radii is None:
        radii = [0.005, 0.01, 0.02]
    
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd,
        o3d.utility.DoubleVector(radii)
    )
    
    return mesh


def simplify_mesh(mesh, target_number_of_triangles=50000):
    """
    网格简化与清理
    
    Args:
        mesh: 三角网格
        target_number_of_triangles: 目标三角形数量
    
    Returns:
        简化后的网格
    """
    mesh_s = mesh.simplify_quadric_decimation(target_number_of_triangles)
    mesh_s.remove_degenerate_triangles()
    mesh_s.remove_duplicated_triangles()
    mesh_s.remove_duplicated_vertices()
    mesh_s.remove_non_manifold_edges()
    
    return mesh_s


def postprocess_mesh(mesh, remove_small_components=True, min_triangle_area=None):
    """
    网格后处理：移除孤立面、计算法线等
    
    Args:
        mesh: 三角网格
        remove_small_components: 是否移除孤立连通分量
        min_triangle_area: 最小三角形面积阈值
    
    Returns:
        处理后的网格
    """
    # 先计算顶点法线
    mesh.compute_vertex_normals()
    
    # 移除孤立连通分量
    if remove_small_components:
        try:
            # 记录原始网格，以便在出现异常或结果为空时回退
            original_mesh = mesh

            triangle_clusters, cluster_n_triangles, cluster_area = (
                mesh.cluster_connected_triangles()
            )
            triangle_clusters = np.asarray(triangle_clusters)
            
            # 保留最大的连通分量
            largest_cluster_idx = np.argmax(cluster_n_triangles)
            triangle_indices = np.where(triangle_clusters == largest_cluster_idx)[0]
            
            # 确保索引有效且在范围内
            max_valid_idx = len(mesh.triangles) - 1
            triangle_indices = triangle_indices[(triangle_indices >= 0) & (triangle_indices <= max_valid_idx)]
            
            if len(triangle_indices) > 0:
                new_mesh = mesh.select_by_index(triangle_indices.tolist(), cleanup=True)
                # 如果新网格为空，则回退到原始网格，避免 Viewer 里什么都不显示
                if len(new_mesh.triangles) > 0:
                    mesh = new_mesh
                else:
                    print("警告：移除孤立分量后网格为空，保留原始网格")
        except Exception as e:
            print(f"警告：移除孤立分量时出错: {e}，跳过此步骤")
    
    return mesh


def reconstruct_mesh_by_groups(pcd, groups, depth=9, scale=1.1, linear_fit=False, density_thresh_percentile=5, progress_callback=None):
    """
    按分组分别重建网格 - 生成大片连接的mesh
    
    Args:
        pcd: 原始点云（未预处理）
        groups: 分组数组，长度与点数相同
        depth: Poisson深度
        scale: 缩放因子
        linear_fit: 是否使用线性拟合
        progress_callback: 进度回调函数
    
    Returns:
        {group_id: mesh} 字典，包含每个分组的网格
    """
    unique_groups = np.unique(groups)
    meshes = {}
    
    for idx, group_id in enumerate(unique_groups):
        if progress_callback:
            progress_callback(f"处理分组 {group_id} ({idx+1}/{len(unique_groups)})...")
        
        # 提取该分组的点
        mask = groups == group_id
        group_points = np.asarray(pcd.points)[mask]
        
        if len(group_points) < 10:
            print(f"警告：分组 {group_id} 点数过少 ({len(group_points)})，跳过")
            continue
        
        # 创建该分组的点云
        group_pcd = o3d.geometry.PointCloud()
        group_pcd.points = o3d.utility.Vector3dVector(group_points)
        
        # 如果原始点云有颜色，也复制对应的颜色
        if pcd.has_colors():
            group_colors = np.asarray(pcd.colors)[mask]
            group_pcd.colors = o3d.utility.Vector3dVector(group_colors)
        
        # 预处理该分组
        if progress_callback:
            progress_callback(f"  预处理分组 {group_id}...")
        
        # 下采样
        group_pcd_down = group_pcd.voxel_down_sample(voxel_size=0.01)
        
        if len(group_pcd_down.points) < 10:
            print(f"警告：分组 {group_id} 下采样后点数过少，跳过")
            continue
        
        # 法线估计
        group_pcd_down.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=0.025,
                max_nn=30
            )
        )
        group_pcd_down.normalize_normals()
        
        # Poisson重建
        if progress_callback:
            progress_callback(f"  重建分组 {group_id}...")
        
        try:
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                group_pcd_down,
                depth=depth,
                scale=scale,
                linear_fit=linear_fit
            )
            
            # 密度过滤
            densities = np.asarray(densities)
            thresh = np.percentile(densities, density_thresh_percentile)
            vertices_to_remove = densities < thresh
            mesh.remove_vertices_by_mask(vertices_to_remove)
            
            # 后处理
            mesh.compute_vertex_normals()
            
            meshes[group_id] = mesh
            print(f"✓ 分组 {group_id}: {len(mesh.triangles)} 个三角形")
        except Exception as e:
            print(f"警告：分组 {group_id} 重建失败: {e}")
    
    return meshes


def export_mesh(mesh, filepath):
    """
    导出网格到文件
    
    Args:
        mesh: 三角网格
        filepath: 输出文件路径（.obj, .ply, .stl）
    
    Returns:
        是否成功
    """
    try:
        # 对于OBJ格式，需要移除三角形法线（OBJ不支持）
        if filepath.lower().endswith('.obj'):
            # 创建副本以避免修改原始网格
            mesh_copy = o3d.geometry.TriangleMesh(mesh)
            # 清除三角形法线
            mesh_copy.triangle_normals = o3d.utility.Vector3dVector()
            o3d.io.write_triangle_mesh(filepath, mesh_copy, write_triangle_uvs=False)
        else:
            o3d.io.write_triangle_mesh(filepath, mesh)
        return True
    except Exception as e:
        raise RuntimeError(f"导出失败: {e}")
