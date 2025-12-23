"""
工具函数：文件读写、格式转换
"""
import numpy as np
import os


def load_xyz_txt(path, max_points=None, parse_mode=0):
    """
    加载 TXT/XYZ 格式点云文件
    支持格式：
    - x y z（3列）
    - x y z group_id（4列，第4列为分组ID）
    - x y z r g b（6列，RGB颜色）
    空格或逗号分隔
    """
    pts = []
    colors = []
    groups = []
    has_color = False
    has_group = False
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                # 支持逗号和空格分隔
                parts = line.replace(',', ' ').split()
                if len(parts) < 3:
                    continue
                
                try:
                    x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                    pts.append([x, y, z])
                    
                    # 解析模式：0 自动；1 仅XYZ；2 XYZ+分组；3 XYZ+RGB
                    if parse_mode == 1:
                        # 仅XYZ，忽略额外列
                        pass
                    elif parse_mode == 2:
                        # 强制第四列为分组ID
                        if len(parts) >= 4:
                            group_id = int(float(parts[3]))
                            groups.append(group_id)
                            has_group = True
                    elif parse_mode == 3:
                        # 强制使用 RGB 颜色（第4-6列）
                        if len(parts) >= 6:
                            r, g, b = float(parts[3]), float(parts[4]), float(parts[5])
                            # 归一化到 [0, 1]
                            if r > 1 or g > 1 or b > 1:
                                r, g, b = r / 255.0, g / 255.0, b / 255.0
                            colors.append([r, g, b])
                            has_color = True
                        elif has_color:
                            colors.append([0.5, 0.5, 0.5])  # 默认灰色
                    else:
                        # 自动模式：保持原有行为
                        # 判断是否有分组信息（4列）
                        if len(parts) == 4:
                            group_id = int(float(parts[3]))
                            groups.append(group_id)
                            has_group = True
                            # 分组模式下没有颜色信息
                        # 如果有颜色信息（6列或以上）
                        elif len(parts) >= 6:
                            r, g, b = float(parts[3]), float(parts[4]), float(parts[5])
                            # 归一化到 [0, 1]
                            if r > 1 or g > 1 or b > 1:
                                r, g, b = r / 255.0, g / 255.0, b / 255.0
                            colors.append([r, g, b])
                            has_color = True
                        elif has_color:
                            colors.append([0.5, 0.5, 0.5])  # 默认灰色
                        
                except ValueError:
                    continue
                
                if max_points and len(pts) >= max_points:
                    break
    except Exception as e:
        raise RuntimeError(f"读取文件失败: {e}")
    
    if not pts:
        raise RuntimeError("文件中没有有效的点云数据")
    
    result = {
        'points': np.asarray(pts, dtype=np.float64),
        'colors': np.asarray(colors, dtype=np.float64) if has_color else None,
        'groups': np.asarray(groups, dtype=np.int32) if has_group else None
    }
    return result


def get_file_size_mb(path):
    """获取文件大小（MB）"""
    try:
        return os.path.getsize(path) / (1024 * 1024)
    except:
        return 0


def estimate_point_count(path):
    """估计点云文件中的点数"""
    try:
        if path.lower().endswith(('.txt', '.xyz')):
            count = 0
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        count += 1
            return count
        else:
            # 对于 PLY/PCD，返回 0（需要加载后才知道）
            return 0
    except:
        return 0
