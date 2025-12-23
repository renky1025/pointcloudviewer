"""
Qt GUI 界面：参数设置、文件加载、进度显示、3D实时预览
"""
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QPushButton, QFileDialog, QProgressBar, QTextEdit, QLabel,
    QSpinBox, QDoubleSpinBox, QCheckBox, QComboBox, QTabWidget,
    QFormLayout, QMessageBox, QScrollArea, QSlider
)
from PySide6.QtCore import Qt, Slot
from PySide6.QtGui import QFont
import open3d as o3d
import numpy as np
import os

from worker import MeshWorker
from point_cloud_loader import PointCloudLoader
from viewer_3d import Viewer3D
from mesh_processing import export_mesh


class ParameterPanel(QWidget):
    """参数设置面板"""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
    
    def init_ui(self):
        layout = QVBoxLayout()
        
        # 创建标签页
        tabs = QTabWidget()
        
        # 标签页 1: 预处理参数
        preprocess_tab = QWidget()
        preprocess_layout = QFormLayout()
        
        self.voxel_size = QDoubleSpinBox()
        self.voxel_size.setValue(0.01)
        self.voxel_size.setRange(0.0001, 1.0)
        self.voxel_size.setSingleStep(0.001)
        preprocess_layout.addRow("体素大小 (Voxel Size):", self.voxel_size)
        
        self.nb_neighbors = QSpinBox()
        self.nb_neighbors.setValue(20)
        self.nb_neighbors.setRange(5, 100)
        preprocess_layout.addRow("去噪邻域点数:", self.nb_neighbors)
        
        self.std_ratio = QDoubleSpinBox()
        self.std_ratio.setValue(2.0)
        self.std_ratio.setRange(0.1, 10.0)
        self.std_ratio.setSingleStep(0.1)
        preprocess_layout.addRow("去噪标准差倍数:", self.std_ratio)
        
        self.parse_mode = QComboBox()
        self.parse_mode.addItems([
            "自动识别",
            "仅XYZ (忽略分组/颜色)",
            "第四列为分组ID",
            "RGB 颜色 (4-6列)"
        ])
        preprocess_layout.addRow("TXT解析模式:", self.parse_mode)
        
        preprocess_tab.setLayout(preprocess_layout)
        tabs.addTab(preprocess_tab, "预处理")
        
        # 标签页 2: 重建方法
        recon_tab = QWidget()
        recon_layout = QFormLayout()
        
        self.recon_method = QComboBox()
        self.recon_method.addItems(["Poisson", "BPA"])
        recon_layout.addRow("重建方法:", self.recon_method)
        
        # 按分组重建选项
        self.reconstruct_by_groups = QCheckBox("按分组分别重建 (推荐)")
        self.reconstruct_by_groups.setChecked(True)
        recon_layout.addRow("", self.reconstruct_by_groups)
        
        # Poisson 参数
        self.poisson_depth = QSpinBox()
        self.poisson_depth.setValue(9)
        self.poisson_depth.setRange(6, 12)
        recon_layout.addRow("Poisson 深度:", self.poisson_depth)
        
        self.poisson_scale = QDoubleSpinBox()
        self.poisson_scale.setValue(1.1)
        self.poisson_scale.setRange(0.5, 2.0)
        self.poisson_scale.setSingleStep(0.1)
        recon_layout.addRow("Poisson 缩放:", self.poisson_scale)
        
        self.poisson_density = QSpinBox()
        self.poisson_density.setValue(5)
        self.poisson_density.setRange(0, 50)
        recon_layout.addRow("密度过滤百分位数:", self.poisson_density)
        
        self.poisson_linear_fit = QCheckBox("使用线性拟合")
        recon_layout.addRow("", self.poisson_linear_fit)
        
        # BPA 参数
        self.bpa_radii = QComboBox()
        self.bpa_radii.addItems([
            "小 (0.005, 0.01, 0.02)",
            "中 (0.01, 0.02, 0.04)",
            "大 (0.02, 0.04, 0.08)"
        ])
        recon_layout.addRow("BPA 球半径:", self.bpa_radii)
        
        recon_tab.setLayout(recon_layout)
        tabs.addTab(recon_tab, "重建方法")
        
        # 标签页 3: 后处理
        post_tab = QWidget()
        post_layout = QFormLayout()
        
        self.remove_small_components = QCheckBox("仅保留最大的连通片")
        self.remove_small_components.setChecked(True)
        post_layout.addRow("", self.remove_small_components)
        
        self.simplify_enabled = QCheckBox("启用网格简化")
        self.simplify_enabled.setChecked(False)
        post_layout.addRow("", self.simplify_enabled)
        
        self.target_triangles = QSpinBox()
        self.target_triangles.setValue(50000)
        self.target_triangles.setRange(1000, 1000000)
        self.target_triangles.setSingleStep(10000)
        post_layout.addRow("目标三角形数:", self.target_triangles)
        
        post_tab.setLayout(post_layout)
        tabs.addTab(post_tab, "后处理")
        
        layout.addWidget(tabs)
        self.setLayout(layout)
    
    def get_params(self):
        """获取所有参数"""
        bpa_radii_map = {
            0: [0.005, 0.01, 0.02],
            1: [0.01, 0.02, 0.04],
            2: [0.02, 0.04, 0.08]
        }
        
        return {
            'preprocess': {
                'voxel_size': self.voxel_size.value(),
                'nb_neighbors': self.nb_neighbors.value(),
                'std_ratio': self.std_ratio.value()
            },
            'parse_mode': self.parse_mode.currentIndex(),
            'reconstruction_method': 'poisson' if self.recon_method.currentIndex() == 0 else 'bpa',
            'reconstruct_by_groups': self.reconstruct_by_groups.isChecked(),
            'poisson': {
                'depth': self.poisson_depth.value(),
                'scale': self.poisson_scale.value(),
                'linear_fit': self.poisson_linear_fit.isChecked(),
                'density_thresh_percentile': self.poisson_density.value()
            },
            'bpa': {
                'radii': bpa_radii_map[self.bpa_radii.currentIndex()]
            },
            'postprocess': {
                'remove_small_components': self.remove_small_components.isChecked()
            },
            'simplify': {
                'enabled': self.simplify_enabled.isChecked(),
                'target_triangles': self.target_triangles.value()
            }
        }


class MainWindow(QMainWindow):
    """主窗口"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("点云 → 网格重建工具 (Open3D + PySide6)")
        self.setGeometry(100, 100, 1600, 900)
        
        self.filepath = None
        self.mesh = None
        self.point_cloud_data = None
        self.worker = None
        self.loader = None  # 点云加载线程
        self.group_checkboxes = {}
        
        self.init_ui()
    
    def init_ui(self):
        """初始化 UI"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout()
        
        # 中间：3D 视图
        self.viewer_3d = Viewer3D()
        
        # 左侧：控制面板
        left_panel = QWidget()
        left_layout = QVBoxLayout()
        
        # 文件加载区
        file_group = QGroupBox("文件加载")
        file_layout = QVBoxLayout()
        
        self.file_label = QLabel("未选择文件")
        self.file_label.setStyleSheet("color: gray;")
        file_layout.addWidget(self.file_label)
        
        self.btn_open = QPushButton("打开点云文件")
        self.btn_open.clicked.connect(self.open_file)
        file_layout.addWidget(self.btn_open)
        
        file_group.setLayout(file_layout)
        left_layout.addWidget(file_group)
        
        # 参数面板
        param_group = QGroupBox("处理参数")
        param_layout = QVBoxLayout()
        self.param_panel = ParameterPanel()
        param_layout.addWidget(self.param_panel)
        param_group.setLayout(param_layout)
        left_layout.addWidget(param_group)
        
        # 操作按钮
        button_group = QGroupBox("操作")
        button_layout = QVBoxLayout()
        
        self.btn_recon = QPushButton("开始重建")
        self.btn_recon.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        self.btn_recon.clicked.connect(self.start_reconstruction)
        button_layout.addWidget(self.btn_recon)
        
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_reconstruction)
        button_layout.addWidget(self.btn_cancel)
        
        self.btn_preview = QPushButton("预览网格")
        self.btn_preview.setEnabled(False)
        self.btn_preview.clicked.connect(self.preview_mesh)
        button_layout.addWidget(self.btn_preview)
        
        self.btn_export = QPushButton("导出网格")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_mesh)
        button_layout.addWidget(self.btn_export)
        
        button_group.setLayout(button_layout)
        left_layout.addWidget(button_group)
        
        # 显示控制
        display_group = QGroupBox("显示控制")
        display_layout = QVBoxLayout()
        
        self.show_points_cb = QCheckBox("显示点云")
        self.show_points_cb.setChecked(True)
        self.show_points_cb.stateChanged.connect(self.on_show_points_changed)
        display_layout.addWidget(self.show_points_cb)
        
        self.show_mesh_cb = QCheckBox("显示网格")
        self.show_mesh_cb.setChecked(False)
        self.show_mesh_cb.stateChanged.connect(self.on_show_mesh_changed)
        display_layout.addWidget(self.show_mesh_cb)
        
        # 点大小调整
        point_size_layout = QHBoxLayout()
        point_size_layout.addWidget(QLabel("点大小:"))
        self.point_size_slider = QSlider(Qt.Horizontal)
        self.point_size_slider.setRange(1, 10)
        self.point_size_slider.setValue(2)
        self.point_size_slider.valueChanged.connect(self.on_point_size_changed)
        point_size_layout.addWidget(self.point_size_slider)
        display_layout.addLayout(point_size_layout)
        
        display_group.setLayout(display_layout)
        left_layout.addWidget(display_group)
        
        # 分组控制
        self.group_control_group = QGroupBox("分组控制")
        self.group_control_layout = QVBoxLayout()
        self.group_control_group.setLayout(self.group_control_layout)
        
        group_scroll = QScrollArea()
        group_scroll.setWidget(self.group_control_group)
        group_scroll.setWidgetResizable(True)
        left_layout.addWidget(group_scroll)
        
        left_layout.addStretch()
        left_panel.setLayout(left_layout)
        
        # 右侧：进度与日志
        right_panel = QWidget()
        right_layout = QVBoxLayout()
        
        # 进度条
        progress_group = QGroupBox("进度")
        progress_layout = QVBoxLayout()
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        progress_layout.addWidget(self.progress_bar)
        
        progress_group.setLayout(progress_layout)
        right_layout.addWidget(progress_group)
        
        # 日志窗口
        log_group = QGroupBox("日志")
        log_layout = QVBoxLayout()
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        font = QFont("Courier")
        font.setPointSize(9)
        self.log_text.setFont(font)
        log_layout.addWidget(self.log_text)
        
        log_group.setLayout(log_layout)
        right_layout.addWidget(log_group)
        
        right_panel.setLayout(right_layout)
        
        # 添加到主布局
        main_layout.addWidget(left_panel, 0)
        main_layout.addWidget(self.viewer_3d, 1)
        main_layout.addWidget(right_panel, 0)
        
        central_widget.setLayout(main_layout)
    
    @Slot()
    def open_file(self):
        """打开文件对话框"""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开点云文件",
            "",
            "点云文件 (*.txt *.xyz *.ply *.pcd);;所有文件 (*.*)"
        )
        
        if path:
            self.filepath = path
            filename = os.path.basename(path)
            self.file_label.setText(f"已选择: {filename}")
            self.file_label.setStyleSheet("color: green;")
            self.log_text.append(f"✓ 已加载文件: {path}")
            
            # 直接加载并显示点云
            self.load_and_display_point_cloud(path)
    
    @Slot()
    def start_reconstruction(self):
        """开始重建"""
        if not self.filepath:
            QMessageBox.warning(self, "警告", "请先选择点云文件")
            return
        
        params = self.param_panel.get_params()
        
        self.log_text.append("\n" + "="*60)
        self.log_text.append("开始重建流程...")
        self.log_text.append(f"文件: {os.path.basename(self.filepath)}")
        self.log_text.append(f"方法: {params['reconstruction_method'].upper()}")
        self.log_text.append("="*60)
        self.log_text.append("⏳ 正在后台处理，请稍候...")
        
        # 禁用所有交互控件
        self.btn_open.setEnabled(False)
        self.btn_recon.setEnabled(False)
        self.btn_preview.setEnabled(False)
        self.btn_export.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.param_panel.setEnabled(False)
        self.show_points_cb.setEnabled(False)
        self.show_mesh_cb.setEnabled(False)
        self.point_size_slider.setEnabled(False)
        
        # 禁用分组控制
        for checkbox in self.group_checkboxes.values():
            checkbox.setEnabled(False)
        
        # 重置进度条
        self.progress_bar.setValue(0)
        
        # 创建并启动工作线程
        self.worker = MeshWorker(self.filepath, params)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_finished)
        self.worker.error.connect(self.on_error)
        self.worker.start()
    
    @Slot()
    def cancel_reconstruction(self):
        """取消重建"""
        if self.worker:
            self.worker.cancel()
            self.log_text.append("⚠ 正在取消操作...")
    
    @Slot(int, str)
    def on_progress(self, value, message):
        """进度更新"""
        self.progress_bar.setValue(value)
        self.log_text.append(f"[{value}%] {message}")
    
    @Slot(object)
    def on_finished(self, result):
        """重建完成"""
        self.mesh = result['mesh']
        self.point_cloud_data = result['point_cloud_data']
        
        # 更新3D视图
        if self.point_cloud_data:
            self.viewer_3d.set_point_cloud(
                self.point_cloud_data['points'],
                self.point_cloud_data['colors'],
                self.point_cloud_data['groups']
            )
        
        self.viewer_3d.set_mesh(self.mesh)
        
        # 更新分组控制
        self.update_group_controls()
        
        # 切换到网格显示
        self.show_points_cb.setChecked(False)
        self.show_mesh_cb.setChecked(True)
        
        # 重新启用所有控件
        self.btn_open.setEnabled(True)
        self.btn_recon.setEnabled(True)
        self.btn_preview.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.param_panel.setEnabled(True)
        self.show_points_cb.setEnabled(True)
        self.show_mesh_cb.setEnabled(True)
        self.point_size_slider.setEnabled(True)
        
        # 重新启用分组控制
        for checkbox in self.group_checkboxes.values():
            checkbox.setEnabled(True)
        
        # 重置进度条
        self.progress_bar.setValue(100)
        
        self.log_text.append("\n" + "="*60)
        self.log_text.append("✓ 重建完成！")
        self.log_text.append(f"  顶点数: {len(self.mesh.vertices)}")
        self.log_text.append(f"  三角形数: {len(self.mesh.triangles)}")
        self.log_text.append("✓ 已切换到网格显示")
        self.log_text.append("="*60)
    
    @Slot(str)
    def on_error(self, error_msg):
        """错误处理"""
        # 重新启用所有控件
        self.btn_open.setEnabled(True)
        self.btn_recon.setEnabled(True)
        self.btn_preview.setEnabled(True)
        self.btn_export.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.param_panel.setEnabled(True)
        self.show_points_cb.setEnabled(True)
        self.show_mesh_cb.setEnabled(True)
        self.point_size_slider.setEnabled(True)
        
        # 重新启用分组控制
        for checkbox in self.group_checkboxes.values():
            checkbox.setEnabled(True)
        
        # 重置进度条
        self.progress_bar.setValue(0)
        
        self.log_text.append("\n" + "="*60)
        self.log_text.append("✗ 错误:")
        self.log_text.append(error_msg)
        self.log_text.append("="*60)
        
        QMessageBox.critical(self, "错误", f"重建失败:\n{error_msg}")
    
    @Slot()
    def preview_mesh(self):
        """预览网格"""
        if not self.mesh:
            QMessageBox.warning(self, "警告", "没有可预览的网格")
            return
        
        self.log_text.append("\n打开 Open3D 预览窗口...")
        try:
            o3d.visualization.draw_geometries([self.mesh])
        except Exception as e:
            QMessageBox.critical(self, "错误", f"预览失败: {e}")
    
    @Slot()
    def export_mesh(self):
        """导出网格"""
        if not self.mesh:
            QMessageBox.warning(self, "警告", "没有可导出的网格")
            return
        
        file_filter = "OBJ 文件 (*.obj);;PLY 文件 (*.ply);;STL 文件 (*.stl)"
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "导出网格",
            "mesh",
            file_filter
        )
        
        if not path:
            return
        
        try:
            export_mesh(self.mesh, path)
            self.log_text.append(f"\n✓ 已导出到: {path}")
            QMessageBox.information(self, "成功", f"网格已导出到:\n{path}")
        except Exception as e:
            self.log_text.append(f"\n✗ 导出失败: {e}")
            QMessageBox.critical(self, "错误", f"导出失败: {e}")
    
    @Slot(int)
    def on_show_points_changed(self, state):
        """显示点云复选框变化"""
        self.viewer_3d.set_show_points(state == Qt.Checked)
    
    @Slot(int)
    def on_show_mesh_changed(self, state):
        """显示网格复选框变化"""
        self.viewer_3d.set_show_mesh(state == Qt.Checked)
    
    @Slot(int)
    def on_point_size_changed(self, value):
        """点大小滑块变化"""
        self.viewer_3d.set_point_size(float(value))
    
    def update_group_controls(self):
        """更新分组控制面板"""
        # 清除旧的控件
        while self.group_control_layout.count():
            item = self.group_control_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        
        self.group_checkboxes.clear()
        
        # 如果没有分组数据，隐藏分组控制
        if not self.point_cloud_data or self.point_cloud_data['groups'] is None:
            label = QLabel("无分组数据")
            label.setStyleSheet("color: gray;")
            self.group_control_layout.addWidget(label)
            return
        
        # 获取唯一的分组ID
        import numpy as np
        unique_groups = np.unique(self.point_cloud_data['groups'])
        
        for group_id in sorted(unique_groups):
            # 创建复选框
            checkbox = QCheckBox(f"分组 {int(group_id)}")
            checkbox.setChecked(True)
            
            # 获取分组颜色
            color = self.viewer_3d.get_group_color(group_id)
            color_str = f"rgb({int(color[0]*255)}, {int(color[1]*255)}, {int(color[2]*255)})"
            checkbox.setStyleSheet(f"color: {color_str}; font-weight: bold;")
            
            # 连接信号 - 使用 toggled 信号而不是 stateChanged
            checkbox.toggled.connect(
                lambda checked, gid=group_id: self.on_group_visibility_changed(gid, checked)
            )
            
            self.group_checkboxes[group_id] = checkbox
            self.group_control_layout.addWidget(checkbox)
    
    def on_group_visibility_changed(self, group_id, visible):
        """分组可见性变化"""
        # visible 是布尔值，True=选中，False=未选中
        self.viewer_3d.set_group_visibility(group_id, visible)
    
    def load_and_display_point_cloud(self, filepath):
        """加载并直接显示点云文件 - 使用后台线程"""
        self.log_text.append(f"\n开始加载点云文件: {os.path.basename(filepath)}")
        
        # 禁用相关控件
        self.btn_open.setEnabled(False)
        self.btn_recon.setEnabled(False)
        
        # 创建加载线程
        params = self.param_panel.get_params()
        parse_mode = params.get('parse_mode', 0)
        self.loader = PointCloudLoader(filepath, parse_mode=parse_mode)
        self.loader.progress.connect(self.on_loader_progress)
        self.loader.finished.connect(self.on_loader_finished)
        self.loader.error.connect(self.on_loader_error)
        self.loader.start()
    
    @Slot(int, str)
    def on_loader_progress(self, value, message):
        """点云加载进度更新"""
        self.progress_bar.setValue(value)
        self.log_text.append(f"[{value}%] {message}")
    
    @Slot(object)
    def on_loader_finished(self, point_cloud_data):
        """点云加载完成"""
        try:
            self.point_cloud_data = point_cloud_data
            
            # 显示点云信息
            stats = point_cloud_data.get('stats', {})
            point_count = stats.get('point_count', 0)
            
            self.log_text.append(f"✓ 已加载 {point_count} 个点")
            
            if 'group_count' in stats:
                self.log_text.append(f"✓ 检测到 {stats['group_count']} 个分组")
                self.log_text.append(f"  分组ID: {stats['groups']}")
            
            # 在3D视图中显示点云
            self.viewer_3d.set_point_cloud(
                point_cloud_data['points'],
                point_cloud_data['colors'],
                point_cloud_data['groups']
            )
            
            # 确保显示点云，隐藏网格
            self.show_points_cb.setChecked(True)
            self.show_mesh_cb.setChecked(False)
            
            # 更新分组控制
            self.update_group_controls()
            
            self.log_text.append("✓ 点云已显示在3D视图中")
            
            # 启用控件
            self.btn_open.setEnabled(True)
            self.btn_recon.setEnabled(True)
            self.progress_bar.setValue(0)
            
        except Exception as e:
            self.log_text.append(f"✗ 处理失败: {e}")
            import traceback
            self.log_text.append(traceback.format_exc())
            self.btn_open.setEnabled(True)
            self.btn_recon.setEnabled(True)
    
    @Slot(str)
    def on_loader_error(self, error_msg):
        """点云加载错误"""
        self.log_text.append(f"✗ 加载失败:")
        self.log_text.append(error_msg)
        
        QMessageBox.critical(self, "加载失败", f"点云加载失败:\n{error_msg}")
        
        # 启用控件
        self.btn_open.setEnabled(True)
        self.btn_recon.setEnabled(True)
        self.progress_bar.setValue(0)
