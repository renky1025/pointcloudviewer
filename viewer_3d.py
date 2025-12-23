"""
3D 渲染视图：使用 PyOpenGL 在 Qt 中嵌入 OpenGL 窗口
支持实时预览点云和网格，支持旋转、缩放、平移
性能优化版本：使用VBO缓存加速渲染
"""
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QSurfaceFormat
from OpenGL.GL import *
from OpenGL.GLU import *
import numpy as np
import math
import ctypes


class Viewer3D(QOpenGLWidget):
    """3D OpenGL 视图 - 性能优化版本"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 设置 OpenGL 格式
        fmt = QSurfaceFormat()
        fmt.setVersion(2, 1)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        self.setFormat(fmt)
        
        # 点云和网格数据
        self.point_cloud = None
        self.point_cloud_colors = None
        self.point_cloud_groups = None
        self.mesh = None
        self.mesh_colors = None
        
        # 显示模式
        self.show_points = True
        self.show_mesh = False
        self.show_normals = False
        self.point_size = 2.0
        
        # 分组可见性
        self.group_visibility = {}
        
        # 相机参数
        self.camera_distance = 50.0
        self.camera_angle_x = 30.0
        self.camera_angle_y = 45.0
        self.camera_center = np.array([0.0, 0.0, 0.0])
        
        # 鼠标交互
        self.last_mouse_x = 0
        self.last_mouse_y = 0
        self.mouse_pressed = False
        self.middle_mouse_pressed = False
        
        # OpenGL 对象 - VBO缓存
        self.vao = None
        self.vbo_points = None
        self.vbo_colors = None
        self.vbo_mesh = None
        self.vbo_mesh_colors = None
        self.vbo_mesh_indices = None
        self.mesh_indices_count = 0
        
        # 分组VBO缓存
        self.group_vbos = {}  # {group_id: {'vbo': vbo_id, 'count': count}}
        self.group_colors_vbos = {}
        
        # 着色器程序
        self.shader_program = None
        
        # 缓存标志
        self.point_cloud_dirty = True
        self.mesh_dirty = True
        
        # 定时器用于连续渲染
        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(16)  # 60 FPS
    
    def initializeGL(self):
        """初始化 OpenGL"""
        # 背景颜色改为浅灰色，便于查看网格
        glClearColor(0.95, 0.95, 0.95, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_POINT_SMOOTH)
        glHint(GL_POINT_SMOOTH_HINT, GL_NICEST)
        
        # 编译着色器
        self.shader_program = self.create_shader_program()
    
    def resizeGL(self, w, h):
        """窗口大小改变"""
        glViewport(0, 0, w, h)
    
    def paintGL(self):
        """绘制场景"""
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        
        # 设置投影矩阵
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        aspect = self.width() / max(self.height(), 1)
        gluPerspective(45.0, aspect, 0.1, 1000.0)
        
        # 设置视图矩阵
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        
        # 相机位置
        angle_x_rad = math.radians(self.camera_angle_x)
        angle_y_rad = math.radians(self.camera_angle_y)
        
        cam_x = self.camera_center[0] + self.camera_distance * math.sin(angle_y_rad) * math.cos(angle_x_rad)
        cam_y = self.camera_center[1] + self.camera_distance * math.sin(angle_x_rad)
        cam_z = self.camera_center[2] + self.camera_distance * math.cos(angle_y_rad) * math.cos(angle_x_rad)
        
        gluLookAt(cam_x, cam_y, cam_z,
                  self.camera_center[0], self.camera_center[1], self.camera_center[2],
                  0, 1, 0)
        
        # 绘制地平面
        self.draw_ground_plane()
        
        # 绘制坐标轴
        self.draw_axes()
        
        # 绘制网格
        if self.show_mesh and self.mesh is not None:
            self.draw_mesh()
        
        # 绘制点云
        if self.show_points and self.point_cloud is not None:
            self.draw_points()
    
    def draw_ground_plane(self):
        """绘制地平面（Y=0处）"""
        if self.point_cloud is None or len(self.point_cloud) == 0:
            return
        
        try:
            # 计算点云的范围
            points = self.point_cloud
            min_x = np.min(points[:, 0])
            max_x = np.max(points[:, 0])
            min_z = np.min(points[:, 2])
            max_z = np.max(points[:, 2])
            
            # 扩展范围
            range_x = max_x - min_x
            range_z = max_z - min_z
            pad = max(range_x, range_z) * 0.1
            
            min_x -= pad
            max_x += pad
            min_z -= pad
            max_z += pad
            
            # 绘制地平面网格（Y=0处）
            glDisable(GL_LIGHTING)
            glLineWidth(0.5)
            glColor4f(0.5, 0.5, 0.5, 0.3)  # 半透明灰色
            
            # 绘制网格线
            grid_step = max(range_x, range_z) / 10.0
            if grid_step > 0:
                glBegin(GL_LINES)
                
                # X方向的网格线
                x = min_x
                while x <= max_x:
                    glVertex3f(x, 0, min_z)
                    glVertex3f(x, 0, max_z)
                    x += grid_step
                
                # Z方向的网格线
                z = min_z
                while z <= max_z:
                    glVertex3f(min_x, 0, z)
                    glVertex3f(max_x, 0, z)
                    z += grid_step
                
                glEnd()
            
            glLineWidth(1.0)
        except Exception as e:
            print(f"地平面绘制错误: {e}")
    
    def draw_axes(self, size=10):
        """绘制坐标轴"""
        glDisable(GL_LIGHTING)
        glLineWidth(2.0)
        
        glBegin(GL_LINES)
        # X 轴 - 红色
        glColor3f(1, 0, 0)
        glVertex3f(0, 0, 0)
        glVertex3f(size, 0, 0)
        
        # Y 轴 - 绿色
        glColor3f(0, 1, 0)
        glVertex3f(0, 0, 0)
        glVertex3f(0, size, 0)
        
        # Z 轴 - 蓝色
        glColor3f(0, 0, 1)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 0, size)
        glEnd()
        
        glLineWidth(1.0)
    
    def draw_points(self):
        """绘制点云 - VBO优化版本"""
        if self.point_cloud is None or len(self.point_cloud) == 0:
            return
        
        # 如果缓存已失效，重新生成VBO
        if self.point_cloud_dirty:
            self._update_point_cloud_vbo()
            self.point_cloud_dirty = False
        
        glPointSize(self.point_size)
        
        # 使用VBO绘制
        if self.point_cloud_groups is not None:
            # 按分组绘制
            for group_id, vbo_data in self.group_vbos.items():
                # 检查分组可见性
                if group_id in self.group_visibility and not self.group_visibility[group_id]:
                    continue
                
                vbo = vbo_data['vbo']
                color_vbo = vbo_data['color_vbo']
                count = vbo_data['count']
                
                # 绑定顶点VBO
                glBindBuffer(GL_ARRAY_BUFFER, vbo)
                glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
                glEnableClientState(GL_VERTEX_ARRAY)
                
                # 绑定颜色VBO
                glBindBuffer(GL_ARRAY_BUFFER, color_vbo)
                glColorPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
                glEnableClientState(GL_COLOR_ARRAY)
                
                # 绘制
                glDrawArrays(GL_POINTS, 0, count)
                
                glDisableClientState(GL_COLOR_ARRAY)
                glDisableClientState(GL_VERTEX_ARRAY)
        else:
            # 无分组，直接绘制
            if self.vbo_points is None:
                self._update_point_cloud_vbo()
            
            # 绑定顶点VBO
            glBindBuffer(GL_ARRAY_BUFFER, self.vbo_points)
            glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
            glEnableClientState(GL_VERTEX_ARRAY)
            
            if self.vbo_colors is not None:
                # 绑定颜色VBO
                glBindBuffer(GL_ARRAY_BUFFER, self.vbo_colors)
                glColorPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
                glEnableClientState(GL_COLOR_ARRAY)
            else:
                glColor3f(1, 1, 1)
            
            # 绘制
            glDrawArrays(GL_POINTS, 0, len(self.point_cloud))
            
            if self.vbo_colors is not None:
                glDisableClientState(GL_COLOR_ARRAY)
            glDisableClientState(GL_VERTEX_ARRAY)
        
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glPointSize(1.0)
    
    def _update_point_cloud_vbo(self):
        """更新点云VBO缓存"""
        if self.point_cloud is None or len(self.point_cloud) == 0:
            return
        
        # 转换坐标（交换Y和Z）
        points = self.point_cloud.copy()
        points[:, [1, 2]] = points[:, [2, 1]]
        points = np.asarray(points, dtype=np.float32)
        
        if self.point_cloud_groups is not None:
            # 按分组分离数据
            self.group_vbos.clear()
            self.group_colors_vbos.clear()
            
            unique_groups = np.unique(self.point_cloud_groups)
            for group_id in unique_groups:
                mask = self.point_cloud_groups == group_id
                group_points = points[mask]
                
                # 生成颜色
                color = self.get_group_color(group_id)
                group_colors = np.full((len(group_points), 3), color, dtype=np.float32)
                
                # 创建VBO
                vbo = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, vbo)
                glBufferData(GL_ARRAY_BUFFER, group_points.nbytes, group_points, GL_STATIC_DRAW)
                
                color_vbo = glGenBuffers(1)
                glBindBuffer(GL_ARRAY_BUFFER, color_vbo)
                glBufferData(GL_ARRAY_BUFFER, group_colors.nbytes, group_colors, GL_STATIC_DRAW)
                
                self.group_vbos[group_id] = {
                    'vbo': vbo,
                    'color_vbo': color_vbo,
                    'count': len(group_points)
                }
        else:
            # 无分组
            self.vbo_points = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, self.vbo_points)
            glBufferData(GL_ARRAY_BUFFER, points.nbytes, points, GL_STATIC_DRAW)
            
            # 处理颜色：优先使用点云自带颜色，否则生成一组随机的非黑白颜色
            if self.point_cloud_colors is not None:
                colors = np.asarray(self.point_cloud_colors, dtype=np.float32)
            else:
                # 随机生成一个基础颜色，避免太接近纯黑或纯白
                base_color = np.random.uniform(0.2, 0.9, size=3).astype(np.float32)
                colors = np.tile(base_color, (len(points), 1)).astype(np.float32)
            
            self.vbo_colors = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, self.vbo_colors)
            glBufferData(GL_ARRAY_BUFFER, colors.nbytes, colors, GL_STATIC_DRAW)
        
        glBindBuffer(GL_ARRAY_BUFFER, 0)
    
    def draw_mesh(self):
        """绘制网格 - VBO优化版本"""
        if self.mesh is None:
            return
        
        # 如果缓存已失效，重新生成VBO
        if self.mesh_dirty:
            self._update_mesh_vbo()
            self.mesh_dirty = False
        
        if self.vbo_mesh is None:
            return
        
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        
        # 设置光源 - 增强光照
        glLight(GL_LIGHT0, GL_POSITION, (10, 10, 10, 0))
        glLight(GL_LIGHT0, GL_AMBIENT, (0.4, 0.4, 0.4, 1))
        glLight(GL_LIGHT0, GL_DIFFUSE, (1.0, 1.0, 1.0, 1))
        glLight(GL_LIGHT0, GL_SPECULAR, (1.0, 1.0, 1.0, 1))
        
        # 设置材质 - 使用更亮的蓝色，增强可见性
        glMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, (0.3, 0.6, 1.0, 1))
        glMaterial(GL_FRONT_AND_BACK, GL_SPECULAR, (1, 1, 1, 1))
        glMaterial(GL_FRONT_AND_BACK, GL_SHININESS, 128)
        
        # 绑定顶点VBO
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_mesh)
        glVertexPointer(3, GL_FLOAT, 0, ctypes.c_void_p(0))
        glEnableClientState(GL_VERTEX_ARRAY)
        
        # 绑定索引缓冲
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.vbo_mesh_indices)
        
        # 绘制
        glDrawElements(GL_TRIANGLES, self.mesh_indices_count, GL_UNSIGNED_INT, ctypes.c_void_p(0))
        
        glDisableClientState(GL_VERTEX_ARRAY)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        
        glDisable(GL_LIGHTING)
    
    def _update_mesh_vbo(self):
        """更新网格VBO缓存"""
        if self.mesh is None:
            return
        
        # 与点云统一坐标系：同样交换 Y / Z 轴
        vertices = np.asarray(self.mesh.vertices, dtype=np.float32)
        if vertices.shape[0] > 0:
            vertices = vertices.copy()
            vertices[:, [1, 2]] = vertices[:, [2, 1]]
        triangles = np.asarray(self.mesh.triangles, dtype=np.uint32).flatten()
        
        # 创建顶点VBO
        self.vbo_mesh = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo_mesh)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        
        # 创建索引VBO
        self.vbo_mesh_indices = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.vbo_mesh_indices)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, triangles.nbytes, triangles, GL_STATIC_DRAW)
        
        self.mesh_indices_count = len(triangles)
        
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
    
    def set_point_cloud(self, points, colors=None, groups=None):
        """设置点云数据"""
        self.point_cloud = points
        self.point_cloud_colors = colors
        self.point_cloud_groups = groups
        self.point_cloud_dirty = True  # 标记缓存失效
        
        # 初始化分组可见性
        if groups is not None:
            unique_groups = np.unique(groups)
            for group_id in unique_groups:
                if group_id not in self.group_visibility:
                    self.group_visibility[group_id] = True
        
        # 计算包围盒中心
        if points is not None and len(points) > 0:
            self.camera_center = np.mean(points, axis=0)
            # 计算合适的相机距离
            distances = np.linalg.norm(points - self.camera_center, axis=1)
            max_distance = np.max(distances)
            self.camera_distance = max_distance * 2.5
        
        self.update()
    
    def set_mesh(self, mesh):
        """设置网格数据"""
        self.mesh = mesh
        self.mesh_dirty = True  # 标记缓存失效
        self.update()
    
    def set_group_visibility(self, group_id, visible):
        """设置分组可见性"""
        self.group_visibility[group_id] = visible
        self.update()
    
    def get_group_color(self, group_id):
        """根据分组ID生成颜色 - 优化的颜色方案"""
        # 使用更多样的颜色，优先使用蓝色和绿色系
        colors = [
            (0.2, 0.5, 1.0),    # 浅蓝
            (0.0, 0.8, 0.2),    # 绿
            (0.1, 0.3, 0.9),    # 深蓝
            (0.2, 0.9, 0.3),    # 浅绿
            (0.0, 0.6, 1.0),    # 中蓝
            (0.4, 1.0, 0.2),    # 黄绿
            (0.3, 0.4, 1.0),    # 紫蓝
            (0.1, 0.7, 0.5),    # 青绿
            (0.5, 0.7, 1.0),    # 浅紫蓝
            (0.3, 0.9, 0.6),    # 浅青绿
            (0.0, 0.5, 0.8),    # 深青
            (0.6, 1.0, 0.4),    # 黄绿2
            (0.2, 0.6, 1.0),    # 蓝2
            (0.1, 0.9, 0.4),    # 绿2
            (0.4, 0.5, 1.0),    # 紫蓝2
        ]
        return colors[group_id % len(colors)]
    
    def set_show_points(self, show):
        """设置是否显示点云"""
        self.show_points = show
        self.update()
    
    def set_show_mesh(self, show):
        """设置是否显示网格"""
        self.show_mesh = show
        self.update()
    
    def set_point_size(self, size):
        """设置点的大小"""
        self.point_size = max(1.0, min(10.0, size))
        self.update()
    
    def mousePressEvent(self, event):
        """鼠标按下"""
        self.last_mouse_x = event.position().x()
        self.last_mouse_y = event.position().y()
        
        # 左键：旋转
        if event.button() == Qt.LeftButton:
            self.mouse_pressed = True
        # 中键：平移
        elif event.button() == Qt.MiddleButton:
            self.middle_mouse_pressed = True
    
    def mouseMoveEvent(self, event):
        """鼠标移动"""
        dx = event.position().x() - self.last_mouse_x
        dy = event.position().y() - self.last_mouse_y
        
        # 左键拖拽：旋转
        if self.mouse_pressed:
            self.camera_angle_y += dx * 0.5
            self.camera_angle_x += dy * 0.5
            
            # 限制 X 轴旋转角度
            self.camera_angle_x = max(-89, min(89, self.camera_angle_x))
        
        # 中键拖拽：平移
        if self.middle_mouse_pressed:
            # 计算相机的右向量和上向量
            angle_x_rad = math.radians(self.camera_angle_x)
            angle_y_rad = math.radians(self.camera_angle_y)
            
            # 右向量
            right_x = math.cos(angle_y_rad)
            right_z = -math.sin(angle_y_rad)
            
            # 上向量
            up_y = 1.0
            
            # 平移
            pan_speed = 0.1
            self.camera_center[0] -= dx * pan_speed * right_x
            self.camera_center[2] -= dx * pan_speed * right_z
            self.camera_center[1] += dy * pan_speed * up_y
        
        self.last_mouse_x = event.position().x()
        self.last_mouse_y = event.position().y()
    
    def mouseReleaseEvent(self, event):
        """鼠标释放"""
        if event.button() == Qt.LeftButton:
            self.mouse_pressed = False
        elif event.button() == Qt.MiddleButton:
            self.middle_mouse_pressed = False
    
    def wheelEvent(self, event):
        """鼠标滚轮缩放"""
        delta = event.angleDelta().y()
        zoom_factor = 1.1 if delta > 0 else 0.9
        self.camera_distance *= zoom_factor
        self.camera_distance = max(1, min(500, self.camera_distance))
    
    def create_shader_program(self):
        """创建着色器程序（简化版，主要使用固定管线）"""
        # 对于简化实现，我们使用固定管线
        # 如需高级功能可后续添加 GLSL 着色器
        return None
    
    def reset_view(self):
        """重置视图"""
        self.camera_angle_x = 30.0
        self.camera_angle_y = 45.0
        if self.point_cloud is not None and len(self.point_cloud) > 0:
            self.camera_center = np.mean(self.point_cloud, axis=0)
            distances = np.linalg.norm(self.point_cloud - self.camera_center, axis=1)
            max_distance = np.max(distances)
            self.camera_distance = max_distance * 2.5
        self.update()
