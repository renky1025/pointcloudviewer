"""
程序入口：启动 Qt 应用
"""
import sys
from PySide6.QtWidgets import QApplication

from gui import MainWindow


def main():
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle('Fusion')
    
    # 创建主窗口
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
