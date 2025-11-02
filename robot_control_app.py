import math
import cv2
from ultralytics import YOLO
import numpy as np
import serial
import serial.tools.list_ports
import time
import threading
import os
import sys
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                             QLabel, QPushButton, QTextEdit, QTabWidget, QFrame,
                             QGridLayout, QProgressBar, QScrollArea, QGroupBox,
                             QLineEdit, QMessageBox, QSlider, QComboBox, QCheckBox,
                             QSpinBox, QDoubleSpinBox, QFileDialog, QSplitter)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QThread, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QPixmap, QImage, QFont, QPalette, QColor, QPainter, QPen
from PyQt6.QtCore import QSize, pyqtProperty
import matplotlib

matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from collections import deque
import random

# Глобальные переменные
r = 0
gamma = 0
alpha = 0
beta = 0
gripper_angle = 0
cal = 1000
pi = math.pi
Y_eff_cm = 0
Z_eff_cm = 0
thumb_pinky_distance = 0
thumb_pinky_min = 50
thumb_pinky_max = 300
is_calibrating_radius = False
is_calibrating_rotation = False
is_calculating_angles = False
is_calibrating_gripper = False
stop_calibration = False

# Параметры манипулятора
c = 17.0
a = 13.0
b = 9.0

WORKSPACE_RADIUS = a + b
WORKSPACE_HEIGHT = c + a + b

# Цветовая схема
COLORS = {
    'primary': '#2196F3',
    'secondary': '#4CAF50',
    'accent': '#FF9800',
    'danger': '#F44336',
    'dark': '#202630',
    'darker': '#1a1f2a',
    'light': '#F5F7FA',
    'success': '#4CAF50',
    'warning': '#FFC107',
    'info': '#00BCD4',
}


class FadeLabel(QLabel):
    def __init__(self, text="", duration=2000, parent=None):
        super().__init__(text, parent)
        self._opacity = 1.0
        self.duration = duration
        self.fade_animation = QPropertyAnimation(self, b"opacity")
        self.fade_animation.setDuration(self.duration)
        self.fade_animation.setStartValue(1.0)
        self.fade_animation.setEndValue(0.0)
        self.fade_animation.finished.connect(self.hide)

    @pyqtProperty(float)
    def opacity(self):
        return self._opacity

    @opacity.setter
    def opacity(self, value):
        self._opacity = value
        style = f"color: rgba(255, 255, 255, {int(value * 255)});"
        self.setStyleSheet(style)

    def showMessage(self, text, color=COLORS['success']):
        self.setText(text)
        self.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.show()
        self.fade_animation.start()


class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor='#2c3e50')
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setStyleSheet("background-color: transparent;")

        # Настройка стиля графика
        self.axes.set_facecolor('#2c3e50')
        self.axes.tick_params(colors='white', which='both')
        self.axes.spines['bottom'].set_color('white')
        self.axes.spines['top'].set_color('white')
        self.axes.spines['right'].set_color('white')
        self.axes.spines['left'].set_color('white')
        self.axes.yaxis.label.set_color('white')
        self.axes.xaxis.label.set_color('white')
        self.axes.title.set_color('white')


class AnalyticsWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.parent = parent
        self.setup_ui()
        self.setup_data_structures()
        self.setup_timers()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        # Заголовок
        header = QLabel("ROBOT ANALYTICS DASHBOARD")
        header.setStyleSheet(f"""
            color: {COLORS['light']}; 
            font-size: 16px; 
            font-weight: bold; 
            padding: 10px;
            background-color: {COLORS['primary']};
            border-radius: 8px;
        """)
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(header)

        # Вкладки аналитики
        analytics_tabs = QTabWidget()

        # Вкладка с графиками
        graphs_tab = self.create_graphs_tab()
        # Вкладка со статистикой
        stats_tab = self.create_stats_tab()
        # Вкладка с тепловой картой
        heatmap_tab = self.create_heatmap_tab()

        analytics_tabs.addTab(graphs_tab, "Real-time Graphs")
        analytics_tabs.addTab(stats_tab, "Performance Stats")
        analytics_tabs.addTab(heatmap_tab, "Workspace Heatmap")

        layout.addWidget(analytics_tabs)

    def create_graphs_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        # Графики в сетке 2x2
        grid_layout = QGridLayout()

        # График углов
        self.angle_canvas = MplCanvas(self, width=5, height=3, dpi=80)
        self.angle_canvas.axes.set_title('Joint Angles Over Time', color='white', pad=10)
        self.angle_canvas.axes.set_xlabel('Time (s)')
        self.angle_canvas.axes.set_ylabel('Angle (degrees)')
        self.angle_canvas.axes.grid(True, alpha=0.3)
        self.angle_line_alpha, = self.angle_canvas.axes.plot([], [], color=COLORS['primary'], linewidth=2,
                                                             label='Alpha')
        self.angle_line_beta, = self.angle_canvas.axes.plot([], [], color=COLORS['secondary'], linewidth=2,
                                                            label='Beta')
        self.angle_line_gamma, = self.angle_canvas.axes.plot([], [], color=COLORS['accent'], linewidth=2, label='Gamma')
        self.angle_canvas.axes.legend(facecolor='#2c3e50', edgecolor='white', labelcolor='white', fontsize=8)
        grid_layout.addWidget(self.angle_canvas, 0, 0)

        # График позиции
        self.position_canvas = MplCanvas(self, width=5, height=3, dpi=80)
        self.position_canvas.axes.set_title('End Effector Position', color='white', pad=10)
        self.position_canvas.axes.set_xlabel('Z (cm)')
        self.position_canvas.axes.set_ylabel('Y (cm)')
        self.position_canvas.axes.grid(True, alpha=0.3)
        self.position_scatter = self.position_canvas.axes.scatter([], [], c=[], cmap='viridis', alpha=0.6, s=20)
        grid_layout.addWidget(self.position_canvas, 0, 1)

        # График gripper
        self.gripper_canvas = MplCanvas(self, width=5, height=3, dpi=80)
        self.gripper_canvas.axes.set_title('Gripper State', color='white', pad=10)
        self.gripper_canvas.axes.set_xlabel('Time (s)')
        self.gripper_canvas.axes.set_ylabel('Gripper Angle (deg)')
        self.gripper_canvas.axes.grid(True, alpha=0.3)
        self.gripper_line, = self.gripper_canvas.axes.plot([], [], color=COLORS['warning'], linewidth=2)
        grid_layout.addWidget(self.gripper_canvas, 1, 0)

        # График скорости
        self.velocity_canvas = MplCanvas(self, width=5, height=3, dpi=80)
        self.velocity_canvas.axes.set_title('Movement Velocity', color='white', pad=10)
        self.velocity_canvas.axes.set_xlabel('Time (s)')
        self.velocity_canvas.axes.set_ylabel('Velocity (cm/s)')
        self.velocity_canvas.axes.grid(True, alpha=0.3)
        self.velocity_line, = self.velocity_canvas.axes.plot([], [], color=COLORS['danger'], linewidth=2)
        grid_layout.addWidget(self.velocity_canvas, 1, 1)

        layout.addLayout(grid_layout)

        return widget

    def create_stats_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        stats_grid = QGridLayout()

        # Статистика использования
        usage_group = QGroupBox("Usage Statistics")
        usage_layout = QGridLayout(usage_group)

        stats_labels = [
            ("Total Operation Time:", "total_time_label"),
            ("Commands Sent:", "commands_label"),
            ("Average Velocity:", "avg_velocity_label"),
            ("Peak Velocity:", "peak_velocity_label"),
            ("Workspace Coverage:", "coverage_label"),
            ("Calibration Count:", "calibration_label"),
            ("Error Rate:", "error_rate_label"),
            ("Efficiency Score:", "efficiency_label")
        ]

        for i, (text, attr_name) in enumerate(stats_labels):
            usage_layout.addWidget(QLabel(text), i, 0)
            label = QLabel("0")
            label.setStyleSheet("color: #FFFFFF; font-weight: bold;")
            setattr(self, attr_name, label)
            usage_layout.addWidget(label, i, 1)

        stats_grid.addWidget(usage_group, 0, 0)

        # Простые индикаторы
        indicators_group = QGroupBox("Performance Metrics")
        indicators_layout = QGridLayout(indicators_group)

        metrics = [
            ("Motion Smoothness:", "smoothness_label"),
            ("Position Accuracy:", "accuracy_label"),
            ("System Reliability:", "reliability_label"),
            ("Productivity:", "productivity_label")
        ]

        for i, (text, attr_name) in enumerate(metrics):
            indicators_layout.addWidget(QLabel(text), i, 0)
            label = QLabel("0%")
            label.setStyleSheet("color: #FFFFFF; font-weight: bold; font-size: 12px;")
            setattr(self, attr_name, label)
            indicators_layout.addWidget(label, i, 1)

        stats_grid.addWidget(indicators_group, 0, 1)

        layout.addLayout(stats_grid)

        # Кнопки управления
        control_layout = QHBoxLayout()
        self.reset_stats_btn = StyledButton("Reset Statistics", 'warning')
        self.reset_stats_btn.clicked.connect(self.reset_statistics)
        control_layout.addWidget(self.reset_stats_btn)

        self.export_stats_btn = StyledButton("Export Data", 'info')
        self.export_stats_btn.clicked.connect(self.export_analytics_data)
        control_layout.addWidget(self.export_stats_btn)

        layout.addLayout(control_layout)

        return widget

    def create_heatmap_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        self.heatmap_canvas = MplCanvas(self, width=6, height=4, dpi=80)
        self.heatmap_canvas.axes.set_title('Workspace Usage Heatmap', color='white', pad=10)
        self.heatmap_canvas.axes.set_xlabel('Z Position (cm)')
        self.heatmap_canvas.axes.set_ylabel('Y Position (cm)')

        # Инициализация тепловой карты
        self.heatmap_data = np.zeros((50, 50))

        # Создаем координатную сетку для тепловой карты
        z_range = np.linspace(-WORKSPACE_RADIUS, WORKSPACE_RADIUS, 50)
        y_range = np.linspace(c, WORKSPACE_HEIGHT, 50)
        self.Z_grid, self.Y_grid = np.meshgrid(z_range, y_range)

        # Инициализируем тепловую карту
        self.heatmap_plot = self.heatmap_canvas.axes.pcolormesh(
            self.Z_grid, self.Y_grid, self.heatmap_data,
            cmap='plasma', shading='auto', alpha=0.7, vmin=0, vmax=1
        )

        # Добавляем границы рабочей зоны
        theta = np.linspace(0, np.pi, 50)
        workspace_z = WORKSPACE_RADIUS * np.cos(theta)
        workspace_y = c + WORKSPACE_RADIUS * np.sin(theta)
        self.heatmap_canvas.axes.plot(workspace_z, workspace_y, 'w--', alpha=0.5, label='Workspace Boundary')

        # Добавляем цветовую шкалу
        self.heatmap_colorbar = self.heatmap_canvas.fig.colorbar(self.heatmap_plot, ax=self.heatmap_canvas.axes)
        self.heatmap_colorbar.set_label('Usage Frequency', color='white')
        self.heatmap_colorbar.ax.yaxis.set_tick_params(color='white')
        self.heatmap_colorbar.outline.set_edgecolor('white')

        # Настраиваем цвета текста цветовой шкалы
        plt.setp(self.heatmap_colorbar.ax.yaxis.get_ticklabels(), color='white')

        self.heatmap_canvas.axes.legend(
            facecolor='#2c3e50',
            edgecolor='white',
            labelcolor='white',
            fontsize=8
        )

        # Устанавливаем пределы осей
        self.heatmap_canvas.axes.set_xlim(-WORKSPACE_RADIUS, WORKSPACE_RADIUS)
        self.heatmap_canvas.axes.set_ylim(c, WORKSPACE_HEIGHT)

        self.heatmap_canvas.axes.grid(True, alpha=0.3, color='white')

        layout.addWidget(self.heatmap_canvas)

        return widget

    def setup_data_structures(self):
        # Данные для графиков
        self.time_data = deque(maxlen=50)
        self.alpha_data = deque(maxlen=50)
        self.beta_data = deque(maxlen=50)
        self.gamma_data = deque(maxlen=50)
        self.gripper_data = deque(maxlen=50)
        self.velocity_data = deque(maxlen=50)
        self.y_positions = deque(maxlen=200)
        self.z_positions = deque(maxlen=200)

        # Данные для тепловой карты
        self.heatmap_counts = np.zeros((50, 50))
        self.max_heatmap_count = 1  # Чтобы избежать деления на ноль

        # Статистика
        self.start_time = time.time()
        self.command_count = 0
        self.error_count = 0
        self.calibration_count = 0
        self.peak_velocity = 0

    def setup_timers(self):
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self.update_analytics)
        self.update_timer.start(500)

    def update_analytics(self):
        try:
            current_time = time.time() - self.start_time

            # Обновляем данные
            self.time_data.append(current_time)
            self.alpha_data.append(alpha)
            self.beta_data.append(beta)
            self.gamma_data.append(gamma)
            self.gripper_data.append(gripper_angle)

            # Добавляем позиции только если они в пределах рабочей зоны
            if self.check_reachability(Y_eff_cm, Z_eff_cm):
                self.y_positions.append(Y_eff_cm)
                self.z_positions.append(Z_eff_cm)

                # Обновляем тепловую карту
                self.update_heatmap_data(Y_eff_cm, Z_eff_cm)

            # Вычисляем скорость
            if len(self.y_positions) > 1 and len(self.z_positions) > 1:
                dt = self.time_data[-1] - self.time_data[-2] if len(self.time_data) > 1 else 0.1
                if dt > 0:
                    dy = self.y_positions[-1] - self.y_positions[-2]
                    dz = self.z_positions[-1] - self.z_positions[-2]
                    velocity = math.sqrt(dy ** 2 + dz ** 2) / dt
                    self.velocity_data.append(velocity)
                    self.peak_velocity = max(self.peak_velocity, velocity)

            # Обновляем тепловую карту
            self.update_heatmap()

            # Обновляем графики
            self.update_graphs()

            # Обновляем статистику
            self.update_statistics()

        except Exception as e:
            print(f"Analytics update error: {e}")

    def update_heatmap_data(self, y, z):
        """Обновляет данные для тепловой карты"""
        try:
            # Находим индексы ячейки для текущей позиции
            y_idx = int((y - c) / (WORKSPACE_HEIGHT - c) * 49)
            z_idx = int((z + WORKSPACE_RADIUS) / (2 * WORKSPACE_RADIUS) * 49)

            # Ограничиваем индексы диапазоном
            y_idx = max(0, min(49, y_idx))
            z_idx = max(0, min(49, z_idx))

            # Увеличиваем счетчик для этой ячейки
            self.heatmap_counts[y_idx, z_idx] += 1
            self.max_heatmap_count = max(self.max_heatmap_count, self.heatmap_counts[y_idx, z_idx])

        except Exception as e:
            print(f"Heatmap data update error: {e}")

    def update_graphs(self):
        try:
            if len(self.time_data) > 0:
                # График углов
                self.angle_line_alpha.set_data(self.time_data, self.alpha_data)
                self.angle_line_beta.set_data(self.time_data, self.beta_data)
                self.angle_line_gamma.set_data(self.time_data, self.gamma_data)
                self.angle_canvas.axes.relim()
                self.angle_canvas.axes.autoscale_view()

                # График позиции
                if len(self.z_positions) > 0 and len(self.y_positions) > 0:
                    colors = np.arange(len(self.z_positions))
                    self.position_scatter.set_offsets(np.column_stack([self.z_positions, self.y_positions]))
                    self.position_scatter.set_array(colors)
                    self.position_canvas.axes.relim()
                    self.position_canvas.axes.autoscale_view()

                # График скорости
                if len(self.velocity_data) > 0:
                    time_for_velocity = list(self.time_data)[-len(self.velocity_data):]
                    self.velocity_line.set_data(time_for_velocity, self.velocity_data)
                    self.velocity_canvas.axes.relim()
                    self.velocity_canvas.axes.autoscale_view()

                # График gripper
                self.gripper_line.set_data(self.time_data, self.gripper_data)
                self.gripper_canvas.axes.relim()
                self.gripper_canvas.axes.autoscale_view()

                # Обновляем canvas
                self.angle_canvas.draw_idle()
                self.position_canvas.draw_idle()
                self.velocity_canvas.draw_idle()
                self.gripper_canvas.draw_idle()

        except Exception as e:
            print(f"Graph update error: {e}")

    def update_heatmap(self):
        """Обновляет отображение тепловой карты"""
        try:
            if self.max_heatmap_count > 0:
                # Нормализуем данные для отображения
                normalized_data = self.heatmap_counts / self.max_heatmap_count

                # Обновляем данные тепловой карты
                self.heatmap_plot.set_array(normalized_data.ravel())

                # Обновляем цветовую шкалу
                self.heatmap_colorbar.update_normal(self.heatmap_plot)

                self.heatmap_canvas.draw_idle()

        except Exception as e:
            print(f"Heatmap update error: {e}")

    def update_statistics(self):
        try:
            # Обновляем текстовые метки статистики
            total_time = time.time() - self.start_time
            self.total_time_label.setText(f"{total_time:.1f}s")
            self.commands_label.setText(str(self.command_count))

            if len(self.velocity_data) > 0:
                avg_velocity = np.mean(list(self.velocity_data))
                self.avg_velocity_label.setText(f"{avg_velocity:.2f} cm/s")
            else:
                self.avg_velocity_label.setText("0 cm/s")

            self.peak_velocity_label.setText(f"{self.peak_velocity:.2f} cm/s")

            # Вычисляем покрытие рабочей зоны на основе тепловой карты
            coverage = (np.count_nonzero(self.heatmap_counts) / self.heatmap_counts.size) * 100
            self.coverage_label.setText(f"{coverage:.1f}%")

            self.calibration_label.setText(str(self.calibration_count))

            # Вычисляем процент ошибок
            if self.command_count > 0:
                error_rate = (self.error_count / self.command_count) * 100
            else:
                error_rate = 0
            self.error_rate_label.setText(f"{error_rate:.1f}%")

            # Вычисляем эффективность
            efficiency = max(0, 100 - error_rate - (100 - coverage) / 2)
            self.efficiency_label.setText(f"{efficiency:.1f}%")

            # Обновляем индикаторы
            smoothness = max(0, 100 - (np.std(list(self.alpha_data) + list(self.beta_data)) * 2)) if len(
                self.alpha_data) > 0 else 0
            accuracy = min(100, coverage * 1.5)
            reliability = max(0, 100 - error_rate * 10)
            productivity = min(100, (self.command_count / (total_time + 1)) * 10)

            self.smoothness_label.setText(f"{smoothness:.0f}%")
            self.accuracy_label.setText(f"{accuracy:.0f}%")
            self.reliability_label.setText(f"{reliability:.0f}%")
            self.productivity_label.setText(f"{productivity:.0f}%")

        except Exception as e:
            print(f"Statistics update error: {e}")

    def check_reachability(self, Y, Z):
        """Проверяет, находится ли точка в пределах рабочей зоны"""
        distance = math.sqrt(Z ** 2 + (Y - c) ** 2)
        return distance <= WORKSPACE_RADIUS and Y >= c and Y <= WORKSPACE_HEIGHT

    def reset_statistics(self):
        self.setup_data_structures()
        if hasattr(self.parent, 'add_to_log'):
            self.parent.add_to_log("Analytics statistics reset", "INFO")

    def export_analytics_data(self):
        try:
            filename, _ = QFileDialog.getSaveFileName(
                self, "Export Analytics Data", "", "CSV Files (*.csv)")

            if filename:
                with open(filename, 'w') as f:
                    f.write("Timestamp,Alpha,Beta,Gamma,Gripper,Y_Position,Z_Position,Velocity\n")
                    for i in range(len(self.time_data)):
                        time_val = self.time_data[i] if i < len(self.time_data) else 0
                        alpha_val = self.alpha_data[i] if i < len(self.alpha_data) else 0
                        beta_val = self.beta_data[i] if i < len(self.beta_data) else 0
                        gamma_val = self.gamma_data[i] if i < len(self.gamma_data) else 0
                        gripper_val = self.gripper_data[i] if i < len(self.gripper_data) else 0
                        y_val = self.y_positions[i] if i < len(self.y_positions) else 0
                        z_val = self.z_positions[i] if i < len(self.z_positions) else 0
                        velocity_val = self.velocity_data[i] if i < len(self.velocity_data) else 0

                        f.write(f"{time_val:.2f},{alpha_val:.2f},{beta_val:.2f},{gamma_val:.2f},"
                                f"{gripper_val:.2f},{y_val:.2f},{z_val:.2f},{velocity_val:.2f}\n")

                if hasattr(self.parent, 'add_to_log'):
                    self.parent.add_to_log(f"Analytics data exported to {filename}", "SUCCESS")
        except Exception as e:
            if hasattr(self.parent, 'add_to_log'):
                self.parent.add_to_log(f"Export error: {e}", "ERROR")


class OptimizedVideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    update_status_signal = pyqtSignal(str, str)
    update_parameters_signal = pyqtSignal(dict)
    hands_detected_signal = pyqtSignal(int)

    def __init__(self, model_path, video_source=0, mode='idle'):
        super().__init__()
        self.model_path = model_path
        self.video_source = video_source
        self.mode = mode
        self.confidence = 0.7
        self.frame_size = 1000
        self.running = False
        self.cap = None
        self.model = None
        self.smoothing_factor = 0.3
        self.prev_alpha = 0
        self.prev_beta = 0
        self.prev_gamma = 0
        self.hands_count = 0

    def initialize_camera(self):
        if self.cap is not None:
            self.cap.release()

        self.cap = cv2.VideoCapture(self.video_source)
        if not self.cap.isOpened():
            for i in range(3):
                self.cap = cv2.VideoCapture(i)
                if self.cap.isOpened():
                    break

        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return True
        return False

    def initialize_model(self):
        try:
            if os.path.exists(self.model_path):
                self.model = YOLO(self.model_path)
                print(f"YOLO модель загружена: {self.model_path}")
                return True
            else:
                print(f"Модель не найдена: {self.model_path}")
                possible_paths = [
                    "best.pt",
                    "weights/best.pt",
                    "runs/pose/train/weights/best.pt",
                    os.path.join(os.path.dirname(__file__), "best.pt")
                ]
                for path in possible_paths:
                    if os.path.exists(path):
                        self.model = YOLO(path)
                        print(f"Модель найдена: {path}")
                        return True
                self.model = None
                return False
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            self.model = None
            return False

    def run(self):
        self.running = True

        if not self.initialize_camera():
            error_msg = f'Не удалось инициализировать камеру: {self.video_source}'
            print(error_msg)
            self.update_status_signal.emit(error_msg, 'danger')
            return

        model_loaded = self.initialize_model()
        if not model_loaded:
            self.update_status_signal.emit('YOLO модель не загружена. Работа в режиме камеры.', 'warning')

        print(f"Видеопоток запущен: {self.video_source}, режим: {self.mode}")
        self.update_status_signal.emit(f'Видеопоток запущен ({self.mode})', 'success')

        frame_count = 0
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Не удалось получить кадр")
                time.sleep(0.1)
                continue

            try:
                processed_frame = self.process_frame(frame)
                self.change_pixmap_signal.emit(processed_frame)
                frame_count += 1

                if frame_count % 100 == 0:
                    if not self.cap.isOpened():
                        self.update_status_signal.emit('Камера отключена', 'danger')
                        break

            except Exception as e:
                print(f"Ошибка обработки кадра: {e}")
                self.change_pixmap_signal.emit(frame)

            time.sleep(0.03)

        self.cleanup()

    def process_frame(self, frame):
        frame = self.resize_frame_optimized(frame, self.frame_size)

        if self.mode == 'idle' or self.model is None:
            if self.model is None:
                cv2.putText(frame, "YOLO MODEL NOT LOADED", (50, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.putText(frame, "Working in camera-only mode", (50, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return frame

        try:
            results = self.model(frame, conf=0.8, verbose=False)
            self.hands_count = len(results[0]) if len(results) > 0 else 0
            self.hands_detected_signal.emit(self.hands_count)

            if self.mode == 'radius_calibration':
                return self.process_radius_calibration(frame, results)
            elif self.mode == 'rotation_calibration':
                return self.process_rotation_calibration(frame, results)
            elif self.mode == 'angles_calculation':
                return self.process_angles_calculation(frame, results)
            elif self.mode == 'gripper_calibration':
                return self.process_gripper_calibration(frame, results)

            return frame
        except Exception as e:
            print(f"Ошибка в process_frame: {e}")
            return frame

    def resize_frame_optimized(self, frame, size):
        h, w = frame.shape[:2]

        scale = size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        final_frame = cv2.resize(resized, (size, size), interpolation=cv2.INTER_CUBIC)

        return final_frame

    def apply_smoothing(self, current_value, previous_value):
        return (current_value * (1 - self.smoothing_factor) +
                previous_value * self.smoothing_factor)

    def process_radius_calibration(self, frame, results):
        global r, thumb_pinky_distance
        max_radius = 0

        for result in results:
            if result.keypoints is not None:
                for person_idx in range(len(result.keypoints.xy)):
                    keypoints = result.keypoints.xy[person_idx].cpu().numpy()
                    confidences = result.keypoints.conf[person_idx].cpu().numpy()

                    if len(confidences) > 0 and confidences[0] > 0.3:
                        palm_x, palm_y = keypoints[0]
                        center_x = frame.shape[1] // 2
                        r_temp = abs(palm_x - center_x)

                        if r_temp > max_radius:
                            max_radius = r_temp
                            r = max_radius

                        thumb_pinky_distance = self.calculate_thumb_pinky_distance(keypoints, confidences)

                        cv2.circle(frame, (center_x, frame.shape[0] // 2), 5, (255, 255, 0), -1)
                        cv2.circle(frame, (int(palm_x), int(palm_y)), 8, (0, 0, 255), -1)
                        cv2.line(frame, (center_x, frame.shape[0] // 2), (int(palm_x), int(palm_y)), (0, 255, 255), 2)
                        self.draw_thumb_pinky_line(frame, keypoints, confidences)

        self.draw_info_panel(frame, "RADIUS CALIBRATION", [
            f"Current Radius: {r:.1f} px",
            f"Finger Distance: {thumb_pinky_distance:.1f} px",
            f"Hands detected: {self.hands_count}"
        ])

        return frame

    def process_rotation_calibration(self, frame, results):
        global gamma, thumb_pinky_distance

        for result in results:
            if result.keypoints is not None:
                for person_idx in range(len(result.keypoints.xy)):
                    keypoints = result.keypoints.xy[person_idx].cpu().numpy()
                    confidences = result.keypoints.conf[person_idx].cpu().numpy()

                    if len(confidences) > 0 and confidences[0] > 0.3:
                        palm_x, palm_y = keypoints[0]
                        center_x = frame.shape[1] // 2
                        Z_distance = palm_x - center_x

                        if r > 0:
                            sin_value = Z_distance / r
                            sin_value = max(min(sin_value, 1.0), -1.0)
                            gamma_rad = math.asin(sin_value)
                            gamma_temp = math.degrees(gamma_rad)
                            gamma = self.apply_smoothing(gamma_temp, self.prev_gamma)
                            self.prev_gamma = gamma
                        else:
                            gamma = 0

                        thumb_pinky_distance = self.calculate_thumb_pinky_distance(keypoints, confidences)

                        cv2.circle(frame, (center_x, frame.shape[0] // 2), 5, (255, 255, 0), -1)
                        cv2.circle(frame, (int(palm_x), int(palm_y)), 8, (255, 0, 0), -1)
                        cv2.line(frame, (center_x, frame.shape[0] // 2), (int(palm_x), int(palm_y)), (0, 255, 255), 2)
                        self.draw_thumb_pinky_line(frame, keypoints, confidences)

        self.draw_info_panel(frame, "ROTATION CALIBRATION", [
            f"Gamma Angle: {gamma:.1f} deg",
            f"Finger Distance: {thumb_pinky_distance:.1f} px",
            f"Hands detected: {self.hands_count}"
        ])

        return frame

    def process_angles_calculation(self, frame, results):
        global alpha, beta, Y_eff_cm, Z_eff_cm, thumb_pinky_distance, gripper_angle

        for result in results:
            if result.keypoints is not None:
                for person_idx in range(len(result.keypoints.xy)):
                    keypoints = result.keypoints.xy[person_idx].cpu().numpy()
                    confidences = result.keypoints.conf[person_idx].cpu().numpy()

                    if len(confidences) > 0 and confidences[0] > 0.3:
                        palm_x, palm_y = keypoints[0]
                        center_x = frame.shape[1] // 2

                        Y_px = frame.shape[0] - palm_y
                        Z_px = palm_x - center_x

                        Y_eff_cm, Z_eff_cm = self.scale_to_workspace(Y_px, Z_px)
                        alpha_temp, beta_temp = self.calculate_manipulator_angles(Y_eff_cm, Z_eff_cm)

                        alpha = self.apply_smoothing(alpha_temp, self.prev_alpha)
                        beta = self.apply_smoothing(beta_temp, self.prev_beta)
                        self.prev_alpha = alpha
                        self.prev_beta = beta

                        thumb_pinky_distance = self.calculate_thumb_pinky_distance(keypoints, confidences)
                        gripper_angle = self.calculate_gripper_angle(thumb_pinky_distance)

                        cv2.circle(frame, (center_x, frame.shape[0] // 2), 5, (255, 255, 0), -1)
                        cv2.circle(frame, (int(palm_x), int(palm_y)), 8, (0, 255, 0), -1)
                        self.draw_thumb_pinky_line(frame, keypoints, confidences)

                        target_x = center_x + int(Z_eff_cm * r / WORKSPACE_RADIUS)
                        target_y = frame.shape[0] - int(Y_eff_cm * r / WORKSPACE_RADIUS)
                        cv2.circle(frame, (target_x, target_y), 6, (0, 255, 255), -1)

        self.draw_info_panel(frame, "ANGLES CALCULATION", [
            f"Alpha: {alpha:.1f} deg, Beta: {beta:.1f} deg",
            f"Gamma: {gamma:.1f} deg",
            f"Gripper: {gripper_angle:.1f} deg",
            f"Position: Y={Y_eff_cm:.1f}cm, Z={Z_eff_cm:.1f}cm",
            f"Hands detected: {self.hands_count}"
        ])

        return frame

    def process_gripper_calibration(self, frame, results):
        global thumb_pinky_distance, thumb_pinky_min, thumb_pinky_max

        for result in results:
            if result.keypoints is not None:
                for person_idx in range(len(result.keypoints.xy)):
                    keypoints = result.keypoints.xy[person_idx].cpu().numpy()
                    confidences = result.keypoints.conf[person_idx].cpu().numpy()

                    if len(confidences) > 0 and confidences[0] > 0.3:
                        thumb_pinky_distance = self.calculate_thumb_pinky_distance(keypoints, confidences)

                        if thumb_pinky_distance < thumb_pinky_min - 5:
                            thumb_pinky_min = thumb_pinky_distance
                        if thumb_pinky_distance > thumb_pinky_max + 5:
                            thumb_pinky_max = thumb_pinky_distance

                        self.draw_thumb_pinky_line(frame, keypoints, confidences)

        self.draw_info_panel(frame, "GRIPPER CALIBRATION", [
            f"Current Distance: {thumb_pinky_distance:.1f} px",
            f"Min: {thumb_pinky_min:.1f} px, Max: {thumb_pinky_max:.1f} px",
            f"Gripper Angle: {self.calculate_gripper_angle(thumb_pinky_distance):.1f} deg",
            "Move hand to set min/max values",
            f"Hands detected: {self.hands_count}"
        ])

        return frame

    def draw_info_panel(self, frame, title, info_lines):
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (450, 50 + len(info_lines) * 30), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(frame, title, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        for i, line in enumerate(info_lines):
            color = (255, 255, 255) if i < 3 else (200, 200, 200)
            font_size = 0.6 if i < 3 else 0.5
            cv2.putText(frame, line, (20, 65 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, font_size, color, 1)

    def calculate_thumb_pinky_distance(self, keypoints, confidences):
        if len(keypoints) >= 21 and len(confidences) >= 21:
            if confidences[4] > 0.5 and confidences[20] > 0.5:
                thumb_x, thumb_y = keypoints[4]
                pinky_x, pinky_y = keypoints[20]
                distance = math.sqrt((thumb_x - pinky_x) ** 2 + (thumb_y - pinky_y) ** 2)
                return distance
        elif len(keypoints) >= 9 and len(confidences) >= 9:
            if confidences[4] > 0.5 and confidences[8] > 0.5:
                thumb_x, thumb_y = keypoints[4]
                finger_x, finger_y = keypoints[8]
                distance = math.sqrt((thumb_x - finger_x) ** 2 + (thumb_y - finger_y) ** 2)
                return distance
        return 0

    def calculate_gripper_angle(self, distance):
        global thumb_pinky_min, thumb_pinky_max

        if thumb_pinky_max - thumb_pinky_min < 10:
            return 0

        normalized = (distance - thumb_pinky_min) / (thumb_pinky_max - thumb_pinky_min)
        normalized = max(0, min(1, normalized))
        angle = normalized * 180

        return angle

    def draw_thumb_pinky_line(self, frame, keypoints, confidences):
        if len(keypoints) >= 21 and len(confidences) >= 21:
            if confidences[0] > 0.3:
                palm_x, palm_y = keypoints[0]
                cv2.circle(frame, (int(palm_x), int(palm_y)), 8, (255, 0, 0), -1)
                cv2.putText(frame, "0", (int(palm_x) + 10, int(palm_y)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

            if confidences[4] > 0.5 and confidences[20] > 0.5:
                thumb_x, thumb_y = keypoints[4]
                pinky_x, pinky_y = keypoints[20]

                cv2.line(frame,
                         (int(thumb_x), int(thumb_y)),
                         (int(pinky_x), int(pinky_y)),
                         (255, 100, 0), 4)

                cv2.circle(frame, (int(thumb_x), int(thumb_y)), 8, (0, 200, 255), -1)
                cv2.putText(frame, "4", (int(thumb_x) + 10, int(thumb_y)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)

                cv2.circle(frame, (int(pinky_x), int(pinky_y)), 8, (0, 200, 255), -1)
                cv2.putText(frame, "20", (int(pinky_x) + 10, int(pinky_y)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)

                mid_x = int((thumb_x + pinky_x) / 2)
                mid_y = int((thumb_y + pinky_y) / 2)
                distance = self.calculate_thumb_pinky_distance(keypoints, confidences)
                cv2.putText(frame, f"{distance:.1f}px", (mid_x, mid_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def scale_to_workspace(self, Y_px, Z_px):
        global r
        if r == 0:
            return 0, 0

        scale_factor = WORKSPACE_RADIUS / r
        Z_cm = Z_px * scale_factor
        Y_cm = Y_px * scale_factor

        Z_cm = max(min(Z_cm, WORKSPACE_RADIUS), -WORKSPACE_RADIUS)
        Y_cm = max(min(Y_cm, WORKSPACE_HEIGHT), c)

        return Y_cm, Z_cm

    def calculate_manipulator_angles(self, Y_eff, Z_eff):
        try:
            if not self.check_reachability(Y_eff, Z_eff):
                Y_eff, Z_eff = self.find_nearest_reachable_point(Y_eff, Z_eff)

            D_sq = (Y_eff - c) ** 2 + Z_eff ** 2
            cos_beta = (D_sq - a ** 2 - b ** 2) / (2 * a * b)
            cos_beta = max(min(cos_beta, 1.0), -1.0)

            beta_rad = math.acos(cos_beta)
            beta_deg = math.degrees(beta_rad)

            K = a + b * math.cos(beta_rad)
            M = b * math.sin(beta_rad)

            denominator = K ** 2 + M ** 2
            if denominator == 0:
                return 0, 0

            sin_alpha = (K * Z_eff - M * (Y_eff - c)) / denominator
            cos_alpha = (K * (Y_eff - c) + M * Z_eff) / denominator

            alpha_rad = math.atan2(sin_alpha, cos_alpha)
            alpha_deg = math.degrees(alpha_rad)

            return alpha_deg, beta_deg

        except Exception as e:
            print(f"Ошибка при вычислении углов: {e}")
            return 0, 0

    def check_reachability(self, Y, Z):
        distance = math.sqrt(Z ** 2 + (Y - c) ** 2)
        if distance <= a + b and Y >= c and Y <= WORKSPACE_HEIGHT:
            return True
        return False

    def find_nearest_reachable_point(self, Y, Z):
        distance = math.sqrt(Z ** 2 + (Y - c) ** 2)

        if distance > a + b:
            scale = (a + b) / distance
            Z_corr = Z * scale
            Y_corr = c + (Y - c) * scale
        elif Y < c:
            Z_corr = Z
            Y_corr = c
        elif Y > WORKSPACE_HEIGHT:
            Z_corr = Z
            Y_corr = WORKSPACE_HEIGHT
        else:
            Z_corr = Z
            Y_corr = Y

        return Y_corr, Z_corr

    def cleanup(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        print("Видеопоток остановлен")

    def stop(self):
        self.running = False
        self.wait()


class StyledButton(QPushButton):
    def __init__(self, text, color='primary', height=50, font_size=14, **kwargs):
        super().__init__(text, **kwargs)
        self.setFixedHeight(height)

        base_style = f"""
            QPushButton {{
                background-color: {COLORS[color]};
                color: white;
                border: none;
                border-radius: 8px;
                font-weight: bold;
                font-size: {font_size}px;
                padding: 10px 15px;
            }}
            QPushButton:hover {{
                background-color: {self.adjust_color(COLORS[color], 1.2)};
            }}
            QPushButton:pressed {{
                background-color: {self.adjust_color(COLORS[color], 0.8)};
            }}
            QPushButton:disabled {{
                background-color: #2a2f3a;
                color: #666666;
            }}
        """

        self.setStyleSheet(base_style)

    def adjust_color(self, hex_color, factor):
        color = QColor(hex_color)
        if factor > 1:
            return color.lighter(int(100 * factor)).name()
        else:
            return color.darker(int(100 * (2 - factor))).name()


class ModernGauge(QWidget):
    def __init__(self, title="", min_val=0, max_val=180, parent=None):
        super().__init__(parent)
        self.title = title
        self.min_val = min_val
        self.max_val = max_val
        self.value = 0
        self.setFixedSize(120, 120)

    def set_value(self, value):
        self.value = max(self.min_val, min(self.max_val, value))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.fillRect(self.rect(), QColor(COLORS['darker']))

        center = self.rect().center()
        radius = min(self.width(), self.height()) // 2 - 10

        pen = QPen(QColor(COLORS['dark']))
        pen.setWidth(8)
        painter.setPen(pen)
        painter.drawArc(center.x() - radius, center.y() - radius,
                        radius * 2, radius * 2, 30 * 16, 300 * 16)

        normalized = (self.value - self.min_val) / (self.max_val - self.min_val)
        angle = 30 + normalized * 300

        pen = QPen(QColor(COLORS['primary']))
        pen.setWidth(8)
        painter.setPen(pen)
        painter.drawArc(center.x() - radius, center.y() - radius,
                        radius * 2, radius * 2, 30 * 16, int(angle - 30) * 16)

        painter.setPen(QColor(COLORS['light']))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                         f"{self.title}\n{self.value:.0f} deg")


class IndustrialRobotApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.ser = None
        self.video_thread = None
        self.auto_send = False
        self.record_mode = False
        self.recorded_data = []
        self.is_fullscreen = False
        self.command_history = []
        self.log_messages = []

        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
            self.model_path = os.path.join(base_dir, 'best.pt')
        else:
            self.model_path = "best.pt"

        if not os.path.exists(self.model_path):
            print(f"ВНИМАНИЕ: Файл модели не найден: {self.model_path}")

        self.init_ui()
        self.setup_video()

        self.showFullScreen()
        self.is_fullscreen = True

    def init_ui(self):
        self.setWindowTitle("INDUSTRIAL ROBOT MANIPULATOR CONTROL SYSTEM")
        self.setGeometry(100, 100, 1600, 1000)
        self.set_dark_theme()

        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(10, 10, 10, 10)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = self.create_left_panel()
        right_panel = self.create_right_panel()

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([500, 900])

        main_layout.addWidget(splitter)

    def set_dark_theme(self):
        app = QApplication.instance()
        app.setStyle("Fusion")

        dark_palette = QPalette()
        dark_palette.setColor(QPalette.ColorRole.Window, QColor(COLORS['dark']))
        dark_palette.setColor(QPalette.ColorRole.WindowText, Qt.GlobalColor.white)
        dark_palette.setColor(QPalette.ColorRole.Base, QColor(COLORS['darker']))
        dark_palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS['dark']))
        dark_palette.setColor(QPalette.ColorRole.ToolTipBase, Qt.GlobalColor.white)
        dark_palette.setColor(QPalette.ColorRole.ToolTipText, Qt.GlobalColor.white)
        dark_palette.setColor(QPalette.ColorRole.Text, Qt.GlobalColor.white)
        dark_palette.setColor(QPalette.ColorRole.Button, QColor(COLORS['dark']))
        dark_palette.setColor(QPalette.ColorRole.ButtonText, Qt.GlobalColor.white)
        dark_palette.setColor(QPalette.ColorRole.BrightText, Qt.GlobalColor.red)
        dark_palette.setColor(QPalette.ColorRole.Link, QColor(42, 130, 218))
        dark_palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS['primary']))
        dark_palette.setColor(QPalette.ColorRole.HighlightedText, Qt.GlobalColor.black)

        app.setPalette(dark_palette)

        app.setStyleSheet("""
            QGroupBox {
                color: #FFFFFF;
                font-weight: bold;
                border: 2px solid #34495e;
                border-radius: 8px;
                margin-top: 1ex;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 8px 0 8px;
            }
            QTabWidget::pane {
                border: 1px solid #34495e;
                border-radius: 4px;
            }
            QTabBar::tab {
                background-color: #2c3e50;
                color: white;
                padding: 8px 16px;
                margin: 2px;
                border-radius: 4px;
            }
            QTabBar::tab:selected {
                background-color: #3498db;
            }
        """)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            if self.is_fullscreen:
                self.showNormal()
                self.is_fullscreen = False
            else:
                self.showFullScreen()
                self.is_fullscreen = True
        elif event.key() == Qt.Key.Key_F11:
            if self.is_fullscreen:
                self.showNormal()
                self.is_fullscreen = False
            else:
                self.showFullScreen()
                self.is_fullscreen = True
        else:
            super().keyPressEvent(event)

    def create_left_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(12)

        header = QLabel("INDUSTRIAL ROBOT CONTROL SYSTEM")
        header.setStyleSheet(f"""
            color: {COLORS['light']}; 
            font-size: 18px; 
            font-weight: bold; 
            padding: 15px;
            background-color: {COLORS['primary']};
            border-radius: 8px;
        """)
        header.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(header)

        tabs = QTabWidget()
        tabs.setStyleSheet("""
            QTabWidget::pane {
                border: 2px solid #34495e;
                border-radius: 6px;
                background-color: #2c3e50;
            }
        """)

        control_tab = self.create_control_tab()
        settings_tab = self.create_settings_tab()
        data_tab = self.create_data_tab()
        analytics_tab = AnalyticsWidget(self)

        tabs.addTab(control_tab, "Control")
        tabs.addTab(settings_tab, "Settings")
        tabs.addTab(data_tab, "Data")
        tabs.addTab(analytics_tab, "Analytics")

        layout.addWidget(tabs)

        return panel

    def create_control_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(12)

        status_group = QGroupBox("SYSTEM STATUS")
        status_layout = QVBoxLayout(status_group)

        self.status_label = QLabel("System ready")
        self.status_label.setStyleSheet(f"color: {COLORS['success']}; font-weight: bold; font-size: 12px;")
        status_layout.addWidget(self.status_label)

        indicators_layout = QHBoxLayout()
        self.camera_status = QLabel("Camera: NO")
        self.model_status = QLabel("Model: NO")
        self.serial_status = QLabel("COM: NO")

        for indicator in [self.camera_status, self.model_status, self.serial_status]:
            indicator.setStyleSheet("font-size: 11px; padding: 5px;")
            indicators_layout.addWidget(indicator)

        status_layout.addLayout(indicators_layout)
        layout.addWidget(status_group)

        connection_group = QGroupBox("DEVICE CONNECTION")
        connection_layout = QGridLayout(connection_group)

        connection_layout.addWidget(QLabel("COM port:"), 0, 0)
        self.port_input = QLineEdit("COM9")
        connection_layout.addWidget(self.port_input, 0, 1)

        self.connect_btn = StyledButton("CONNECT", 'primary')
        self.connect_btn.clicked.connect(self.connect_serial)
        connection_layout.addWidget(self.connect_btn, 0, 2)

        self.auto_send_cb = QCheckBox("Auto-send")
        self.auto_send_cb.stateChanged.connect(self.toggle_auto_send)
        connection_layout.addWidget(self.auto_send_cb, 1, 0, 1, 2)

        self.record_cb = QCheckBox("Record trajectory")
        self.record_cb.stateChanged.connect(self.toggle_record_mode)
        connection_layout.addWidget(self.record_cb, 1, 2)

        layout.addWidget(connection_group)

        control_group = QGroupBox("MANIPULATOR CONTROL")
        control_layout = QVBoxLayout(control_group)

        control_buttons = [
            ("RADIUS CALIBRATION", self.start_radius_calibration, 'primary'),
            ("ROTATION CALIBRATION", self.start_rotation_calibration, 'primary'),
            ("CALCULATE ANGLES α,β", self.start_angles_calculation, 'primary'),
            ("GRIPPER CALIBRATION", self.start_gripper_calibration, 'accent'),
        ]

        for text, handler, color in control_buttons:
            btn = StyledButton(text, color, height=45, font_size=12)
            btn.clicked.connect(handler)
            control_layout.addWidget(btn)

        gripper_calibration_layout = QHBoxLayout()
        self.set_min_btn = StyledButton("SET MIN", 'warning', height=35)
        self.set_min_btn.clicked.connect(self.set_min_distance)
        gripper_calibration_layout.addWidget(self.set_min_btn)

        self.set_max_btn = StyledButton("SET MAX", 'warning', height=35)
        self.set_max_btn.clicked.connect(self.set_max_distance)
        gripper_calibration_layout.addWidget(self.set_max_btn)

        control_layout.addLayout(gripper_calibration_layout)

        self.stop_btn = StyledButton("STOP ALL PROCESSES", 'danger', height=45)
        self.stop_btn.clicked.connect(self.stop_all_processes)
        control_layout.addWidget(self.stop_btn)

        self.stop_calibration_btn = StyledButton("FINISH CALIBRATION", 'success', height=45)
        self.stop_calibration_btn.clicked.connect(self.stop_calibration)
        self.stop_calibration_btn.setVisible(False)
        control_layout.addWidget(self.stop_calibration_btn)

        layout.addWidget(control_group)

        params_group = QGroupBox("SYSTEM PARAMETERS")
        params_layout = QGridLayout(params_group)

        parameters = [
            ("Radius:", "radius_label"),
            ("Rotation (γ):", "rotation_label"),
            ("Angle Alpha:", "alpha_label"),
            ("Angle Beta:", "beta_label"),
            ("Gripper Angle:", "gripper_label"),
            ("Finger Distance:", "finger_distance_label"),
            ("Min/Max Distance:", "min_max_label"),
            ("Coordinate Y:", "coords_label_y"),
            ("Coordinate Z:", "coords_label_z"),
            ("Reachability:", "reach_label"),
            ("Operation Mode:", "mode_label"),
            ("Hands Detected:", "hands_label")
        ]

        for i, (label_text, attr_name) in enumerate(parameters):
            params_layout.addWidget(QLabel(label_text), i, 0)
            label = QLabel("0" if "angle" not in label_text.lower() else "0 deg")
            setattr(self, attr_name, label)

            if "gripper" in attr_name:
                label.setStyleSheet(f"color: {COLORS['accent']}; font-weight: bold;")
            elif "reach" in attr_name:
                label.setStyleSheet(f"color: {COLORS['success']};")
            elif "mode" in attr_name:
                label.setStyleSheet(f"color: {COLORS['warning']};")
            else:
                label.setStyleSheet("color: #FFFFFF;")

            params_layout.addWidget(label, i, 1)

        layout.addWidget(params_group)

        return widget

    def create_settings_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(12)

        cam_group = QGroupBox("CAMERA SETTINGS")
        cam_layout = QGridLayout(cam_group)

        cam_layout.addWidget(QLabel("Video source:"), 0, 0)
        self.cam_input = QLineEdit("0")
        cam_layout.addWidget(self.cam_input, 0, 1)

        self.test_cam_btn = StyledButton("Test", 'info', height=30)
        self.test_cam_btn.clicked.connect(self.test_camera)
        cam_layout.addWidget(self.test_cam_btn, 0, 2)

        cam_layout.addWidget(QLabel("Confidence:"), 1, 0)
        self.conf_input = QDoubleSpinBox()
        self.conf_input.setRange(0.1, 1.0)
        self.conf_input.setValue(0.8)
        self.conf_input.setSingleStep(0.1)
        cam_layout.addWidget(self.conf_input, 1, 1)

        cam_layout.addWidget(QLabel("Smoothing:"), 2, 0)
        self.smoothing_input = QDoubleSpinBox()
        self.smoothing_input.setRange(0.0, 1.0)
        self.smoothing_input.setValue(0.3)
        self.smoothing_input.setSingleStep(0.1)
        cam_layout.addWidget(self.smoothing_input, 2, 1)

        layout.addWidget(cam_group)

        comm_group = QGroupBox("COMMUNICATION SETTINGS")
        comm_layout = QGridLayout(comm_group)

        comm_layout.addWidget(QLabel("Baud rate:"), 0, 0)
        self.baud_input = QComboBox()
        self.baud_input.addItems(["9600", "115200", "57600", "38400", "19200"])
        self.baud_input.setCurrentText("9600")
        comm_layout.addWidget(self.baud_input, 0, 1)

        comm_layout.addWidget(QLabel("Data format:"), 1, 0)
        self.format_label = QLabel("A,B,G,GR\\n (Alpha,Beta,Gamma,Gripper)")
        comm_layout.addWidget(self.format_label, 1, 1)

        layout.addWidget(comm_group)

        robot_group = QGroupBox("MANIPULATOR PARAMETERS")
        robot_layout = QGridLayout(robot_group)

        robot_params = [
            ("Length c (cm):", "c_input", 17.0),
            ("Length a (cm):", "a_input", 13.0),
            ("Length b (cm):", "b_input", 9.0),
        ]

        for i, (label, attr, default) in enumerate(robot_params):
            robot_layout.addWidget(QLabel(label), i, 0)
            spinbox = QDoubleSpinBox()
            spinbox.setRange(1.0, 50.0)
            spinbox.setValue(default)
            spinbox.setSingleStep(0.5)
            setattr(self, attr, spinbox)
            robot_layout.addWidget(spinbox, i, 1)

        self.update_robot_btn = StyledButton("Update Parameters", 'secondary', height=35)
        self.update_robot_btn.clicked.connect(self.update_robot_params)
        robot_layout.addWidget(self.update_robot_btn, 3, 0, 1, 2)

        layout.addWidget(robot_group)

        return widget

    def create_data_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(12)

        data_viz_group = QGroupBox("DATA VISUALIZATION")
        data_layout = QHBoxLayout(data_viz_group)

        self.alpha_gauge = ModernGauge("Alpha", 0, 180)
        self.beta_gauge = ModernGauge("Beta", 0, 180)
        self.gripper_gauge = ModernGauge("Gripper", 0, 180)

        for gauge in [self.alpha_gauge, self.beta_gauge, self.gripper_gauge]:
            data_layout.addWidget(gauge)

        layout.addWidget(data_viz_group)

        log_group = QGroupBox("SYSTEM LOG CONSOLE")
        log_layout = QVBoxLayout(log_group)

        self.log_console = QTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumHeight(250)
        self.log_console.setStyleSheet("""
            QTextEdit {
                background-color: #1a1a1a;
                color: #00ff00;
                font-family: 'Courier New';
                font-size: 10px;
                border: 1px solid #34495e;
                border-radius: 4px;
                padding: 5px;
            }
        """)
        log_layout.addWidget(self.log_console)

        # Добавляем начальное сообщение в лог
        self.add_to_log("System initialized", "INFO")

        layout.addWidget(log_group)

        data_control_group = QGroupBox("DATA MANAGEMENT")
        data_control_layout = QHBoxLayout(data_control_group)

        self.save_data_btn = StyledButton("Save Data", 'info')
        self.save_data_btn.clicked.connect(self.save_data)
        data_control_layout.addWidget(self.save_data_btn)

        self.clear_log_btn = StyledButton("Clear Log", 'warning')
        self.clear_log_btn.clicked.connect(self.clear_log)
        data_control_layout.addWidget(self.clear_log_btn)

        layout.addWidget(data_control_group)

        return widget

    def create_right_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(12)

        video_group = QGroupBox("VIDEO STREAM (1000×1000)")
        video_layout = QVBoxLayout(video_group)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(400, 400)
        self.video_label.setStyleSheet("""
            background-color: #1a1a1a; 
            border: 2px solid #34495e; 
            border-radius: 8px;
        """)
        video_layout.addWidget(self.video_label)

        stats_layout = QHBoxLayout()
        self.fps_label = QLabel("FPS: --")
        self.resolution_label = QLabel("Resolution: --")

        for label in [self.fps_label, self.resolution_label]:
            label.setStyleSheet("color: #cccccc; font-size: 11px;")
            stats_layout.addWidget(label)

        stats_layout.addStretch()
        video_layout.addLayout(stats_layout)

        layout.addWidget(video_group)

        manipulator_group = QGroupBox("MANIPULATOR AND GRIPPER SCHEME")
        manipulator_layout = QHBoxLayout(manipulator_group)

        self.manipulator_label = QLabel()
        self.manipulator_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.manipulator_label.setMinimumSize(480, 320)
        self.manipulator_label.setStyleSheet("""
            background-color: #1a1a1a; 
            border: 2px solid #34495e; 
            border-radius: 8px;
        """)
        manipulator_layout.addWidget(self.manipulator_label)

        control_panel = QVBoxLayout()

        self.send_angles_btn = StyledButton("SEND ALL ANGLES AND GRIPPER", 'success', height=80)
        self.send_angles_btn.clicked.connect(self.send_all_angles)
        control_panel.addWidget(self.send_angles_btn)

        gripper_slider_layout = QVBoxLayout()
        gripper_slider_layout.addWidget(QLabel("MANUAL GRIPPER:"))

        self.gripper_slider = QSlider(Qt.Orientation.Horizontal)
        self.gripper_slider.setMinimum(0)
        self.gripper_slider.setMaximum(180)
        self.gripper_slider.setValue(0)
        self.gripper_slider.valueChanged.connect(self.on_gripper_slider_changed)
        gripper_slider_layout.addWidget(self.gripper_slider)

        self.gripper_slider_label = QLabel("0 deg")
        self.gripper_slider_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.gripper_slider_label.setStyleSheet(f"color: {COLORS['accent']}; font-weight: bold;")
        gripper_slider_layout.addWidget(self.gripper_slider_label)

        self.send_gripper_btn = StyledButton("SEND GRIPPER", 'accent')
        self.send_gripper_btn.clicked.connect(self.send_gripper_only)
        gripper_slider_layout.addWidget(self.send_gripper_btn)

        control_panel.addLayout(gripper_slider_layout)

        self.send_status_label = FadeLabel("", 2000)
        self.send_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        control_panel.addWidget(self.send_status_label)

        control_panel.addStretch()
        manipulator_layout.addLayout(control_panel)

        layout.addWidget(manipulator_group)

        return panel

    def setup_video(self):
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_ui)
        self.timer.start(100)

        self.fps_timer = QTimer()
        self.fps_timer.timeout.connect(self.update_fps)
        self.fps_timer.start(1000)

        self.frame_count = 0
        self.fps = 0

        self.start_video_thread('idle')

    def update_fps(self):
        self.fps = self.frame_count
        self.frame_count = 0
        self.fps_label.setText(f"FPS: {self.fps}")

    def test_camera(self):
        try:
            source = self.cam_input.text()
            if source.isdigit():
                source = int(source)

            cap = cv2.VideoCapture(source)
            if cap.isOpened():
                ret, frame = cap.read()
                cap.release()
                if ret:
                    self.update_status("Camera working normally", 'success')
                else:
                    self.update_status("Failed to get frame", 'danger')
            else:
                self.update_status("Failed to open camera", 'danger')
        except Exception as e:
            self.update_status(f"Camera test error: {e}", 'danger')

    def update_robot_params(self):
        global c, a, b, WORKSPACE_RADIUS, WORKSPACE_HEIGHT

        try:
            c = self.c_input.value()
            a = self.a_input.value()
            b = self.b_input.value()

            WORKSPACE_RADIUS = a + b
            WORKSPACE_HEIGHT = c + a + b

            self.update_status("Manipulator parameters updated", 'success')
        except Exception as e:
            self.update_status(f"Parameter update error: {e}", 'danger')

    def toggle_auto_send(self, state):
        self.auto_send = (state == Qt.CheckState.Checked.value)
        if self.auto_send:
            self.update_status("Auto-send enabled", 'success')
        else:
            self.update_status("Auto-send disabled", 'warning')

    def toggle_record_mode(self, state):
        self.record_mode = (state == Qt.CheckState.Checked.value)
        if self.record_mode:
            self.recorded_data = []
            self.update_status("Trajectory recording started", 'warning')
        else:
            self.update_status("Trajectory recording finished", 'success')

    def save_data(self):
        try:
            if not self.recorded_data:
                self.update_status("No data to save", 'warning')
                self.add_to_log("No recorded data to save", "WARNING")
                return

            filename, selected_filter = QFileDialog.getSaveFileName(
                self, "Save Data", "",
                "CSV Files (*.csv);;Text Files (*.txt);;All Files (*)"
            )

            if filename:
                if not filename.endswith(('.csv', '.txt')):
                    if selected_filter.startswith("CSV"):
                        filename += '.csv'
                    else:
                        filename += '.txt'

                with open(filename, 'w', encoding='utf-8') as f:
                    if filename.endswith('.csv'):
                        f.write("Timestamp,Alpha,Beta,Gamma,Gripper,Y_Position,Z_Position\n")
                        for data in self.recorded_data:
                            f.write(
                                f"{data[6]:.3f},{data[0]:.2f},{data[1]:.2f},{data[2]:.2f},{data[3]:.2f},{data[4]:.2f},{data[5]:.2f}\n")
                    else:
                        f.write("Robot Trajectory Data\n")
                        f.write("=" * 50 + "\n")
                        f.write(f"Recorded on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"Total points: {len(self.recorded_data)}\n")
                        f.write("=" * 50 + "\n")
                        f.write("Time(s)  Alpha(deg) Beta(deg) Gamma(deg) Gripper(deg) Y(cm)    Z(cm)\n")
                        f.write("-" * 80 + "\n")
                        for data in self.recorded_data:
                            f.write(
                                f"{data[6]:7.3f} {data[0]:9.2f} {data[1]:9.2f} {data[2]:10.2f} {data[3]:12.2f} {data[4]:6.2f} {data[5]:7.2f}\n")

                success_msg = f"Data saved to {filename} ({len(self.recorded_data)} points)"
                self.update_status(success_msg, 'success')
                self.add_to_log(success_msg, "SUCCESS")

        except Exception as e:
            error_msg = f"Save error: {str(e)}"
            self.update_status(error_msg, 'danger')
            self.add_to_log(error_msg, "ERROR")

    def clear_log(self):
        self.log_messages = []
        self.log_console.clear()
        self.add_to_log("Log cleared", "INFO")

    def add_to_log(self, message, message_type="INFO"):
        timestamp = time.strftime("%H:%M:%S")

        if message_type == "ERROR":
            color = "#ff4444"
            prefix = "ERROR"
        elif message_type == "WARNING":
            color = "#ffaa00"
            prefix = "WARN"
        elif message_type == "SUCCESS":
            color = "#44ff44"
            prefix = "SUCCESS"
        else:
            color = "#ffffff"
            prefix = "INFO"

        log_entry = f"[{timestamp}] [{prefix}] {message}"
        self.log_messages.append(log_entry)

        self.update_log_display()

        self.log_console.verticalScrollBar().setValue(
            self.log_console.verticalScrollBar().maximum()
        )

    def update_log_display(self):
        max_lines = 100
        if len(self.log_messages) > max_lines:
            self.log_messages = self.log_messages[-max_lines:]

        html_content = "<pre style='color: #cccccc; font-family: Courier New; font-size: 10px;'>"
        for line in self.log_messages:
            if "[ERROR]" in line:
                html_content += f"<span style='color: #ff4444;'>{line}</span><br>"
            elif "[WARN]" in line:
                html_content += f"<span style='color: #ffaa00;'>{line}</span><br>"
            elif "[SUCCESS]" in line:
                html_content += f"<span style='color: #44ff44;'>{line}</span><br>"
            else:
                html_content += f"<span style='color: #ffffff;'>{line}</span><br>"
        html_content += "</pre>"

        self.log_console.setHtml(html_content)

    def connect_serial(self):
        port = self.port_input.text()
        baud = self.baud_input.currentText()

        try:
            baud_rate = int(baud)
        except:
            baud_rate = 9600

        try:
            if self.ser and self.ser.is_open:
                self.ser.close()

            self.ser = serial.Serial(port, baud_rate, timeout=1)
            time.sleep(2)

            self.serial_status.setText("COM: YES")
            self.update_status(f'COM port {port} connected', 'success')
            self.add_to_log(f"Serial connection established: {port} at {baud} baud", "SUCCESS")

        except Exception as e:
            self.serial_status.setText("COM: NO")
            error_msg = f'Connection error: {e}'
            self.update_status(error_msg, 'danger')
            self.add_to_log(f"Serial connection failed: {e}", "ERROR")

    def start_video_thread(self, mode='idle'):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.video_thread.wait()

        video_source = self.cam_input.text()
        try:
            if video_source.isdigit():
                video_source = int(video_source)
            else:
                if not os.path.exists(video_source):
                    video_source = 0
        except:
            video_source = 0

        try:
            confidence = float(self.conf_input.value())
            smoothing = float(self.smoothing_input.value())
        except:
            confidence = 0.8
            smoothing = 0.3

        self.video_thread = OptimizedVideoThread(self.model_path, video_source, mode)
        self.video_thread.confidence = confidence
        self.video_thread.smoothing_factor = smoothing
        self.video_thread.change_pixmap_signal.connect(self.update_video_frame)
        self.video_thread.update_status_signal.connect(self.update_status)
        self.video_thread.hands_detected_signal.connect(self.update_hands_count)
        self.video_thread.start()

        self.camera_status.setText("Camera: YES")
        if self.video_thread.model is not None:
            self.model_status.setText("Model: YES")
            self.add_to_log("YOLO model loaded successfully", "SUCCESS")
        else:
            self.model_status.setText("Model: NO")
            self.add_to_log("YOLO model not found - running in camera mode", "WARNING")

        self.add_to_log(f"Video stream started in {mode} mode", "INFO")

    def update_video_frame(self, cv_img):
        try:
            self.frame_count += 1
            qt_img = self.convert_cv_qt(cv_img)
            self.video_label.setPixmap(qt_img)
        except Exception as e:
            print(f"Video update error: {e}")

    def convert_cv_qt(self, cv_img):
        try:
            rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            p = convert_to_Qt_format.scaled(
                self.video_label.width(),
                self.video_label.height(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            return QPixmap.fromImage(p)
        except Exception as e:
            print(f"Conversion error: {e}")
            pixmap = QPixmap(500, 500)
            pixmap.fill(Qt.GlobalColor.black)
            return pixmap

    def update_status(self, message, status_type):
        self.status_label.setText(message)
        color = COLORS.get(status_type, COLORS['light'])
        self.status_label.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 12px;")

        log_type = "INFO"
        if status_type == 'danger':
            log_type = "ERROR"
        elif status_type == 'warning':
            log_type = "WARNING"
        elif status_type == 'success':
            log_type = "SUCCESS"

        self.add_to_log(message, log_type)

    def update_hands_count(self, count):
        self.hands_label.setText(str(count))

    def update_ui(self):
        global r, gamma, alpha, beta, Y_eff_cm, Z_eff_cm, thumb_pinky_distance, gripper_angle
        global thumb_pinky_min, thumb_pinky_max

        self.radius_label.setText(f'{r:.1f} px')
        self.rotation_label.setText(f'{gamma:.1f} deg')
        self.alpha_label.setText(f'{alpha:.1f} deg')
        self.beta_label.setText(f'{beta:.1f} deg')
        self.gripper_label.setText(f'{gripper_angle:.1f} deg')
        self.finger_distance_label.setText(f'{thumb_pinky_distance:.1f} px')
        self.min_max_label.setText(f'{thumb_pinky_min:.1f}/{thumb_pinky_max:.1f} px')
        self.coords_label_y.setText(f'{Y_eff_cm:.1f} cm')
        self.coords_label_z.setText(f'{Z_eff_cm:.1f} cm')

        if not self.gripper_slider.isSliderDown():
            self.gripper_slider.setValue(int(gripper_angle))
            self.gripper_slider_label.setText(f"{int(gripper_angle)} deg")

        self.alpha_gauge.set_value(alpha)
        self.beta_gauge.set_value(beta)
        self.gripper_gauge.set_value(gripper_angle)

        is_reachable = self.check_reachability(Y_eff_cm, Z_eff_cm)
        if is_reachable:
            self.reach_label.setText('REACHABLE')
            self.reach_label.setStyleSheet(f"color: {COLORS['success']};")
        else:
            self.reach_label.setText('OUT OF RANGE')
            self.reach_label.setStyleSheet(f"color: {COLORS['danger']};")

        if self.auto_send and self.ser and self.ser.is_open:
            self.send_all_angles(silent=True)

        if self.record_mode:
            timestamp = time.time()
            self.recorded_data.append([
                alpha, beta, gamma, gripper_angle,
                Y_eff_cm, Z_eff_cm, timestamp
            ])

        self.draw_manipulator()

    def check_reachability(self, Y, Z):
        distance = math.sqrt(Z ** 2 + (Y - c) ** 2)
        if distance <= a + b and Y >= c and Y <= WORKSPACE_HEIGHT:
            return True
        return False

    def draw_manipulator(self):
        try:
            width, height = 480, 320
            img = np.ones((height, width, 3), dtype=np.uint8) * 40

            alpha_rad = math.radians(alpha)
            beta_rad = math.radians(beta)

            scale = 4
            base_x, base_y = width // 2, height - 30
            j1_x = base_x
            j1_y = base_y - int(c * scale)
            j2_x = j1_x + int(a * scale * math.sin(alpha_rad))
            j2_y = j1_y - int(a * scale * math.cos(alpha_rad))
            end_x = j2_x + int(b * scale * math.sin(alpha_rad + beta_rad))
            end_y = j2_y - int(b * scale * math.cos(alpha_rad + beta_rad))

            center_x, center_y = base_x, base_y - int(c * scale)
            radius = int(WORKSPACE_RADIUS * scale)
            cv2.ellipse(img, (center_x, center_y), (radius, radius), 0, 0, 180, (60, 60, 80), 2)

            cv2.line(img, (base_x, base_y), (j1_x, j1_y), (0, 200, 200), 6)
            cv2.line(img, (j1_x, j1_y), (j2_x, j2_y), (0, 180, 0), 5)
            cv2.line(img, (j2_x, j2_y), (end_x, end_y), (200, 0, 0), 5)

            gripper_width = int((gripper_angle / 180.0) * 50)
            cv2.rectangle(img,
                          (end_x - gripper_width, end_y - 10),
                          (end_x + gripper_width, end_y + 10),
                          (255, 100, 0), -1)

            cv2.circle(img, (base_x, base_y), 8, (255, 255, 255), -1)
            cv2.circle(img, (j1_x, j1_y), 7, (255, 255, 255), -1)
            cv2.circle(img, (j2_x, j2_y), 7, (255, 255, 255), -1)
            cv2.circle(img, (end_x, end_y), 10, (0, 0, 255), -1)

            target_x = base_x + int(Z_eff_cm * scale)
            target_y = base_y - int(Y_eff_cm * scale)

            if self.check_reachability(Y_eff_cm, Z_eff_cm):
                target_color = (0, 255, 0)
            else:
                target_color = (0, 0, 255)

            cv2.circle(img, (target_x, target_y), 12, target_color, -1)
            cv2.circle(img, (target_x, target_y), 12, (255, 255, 255), 2)
            cv2.putText(img, "TARGET", (target_x + 15, target_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, target_color, 2)

            info_bg = np.ones((80, width, 3), dtype=np.uint8) * 30
            img = np.vstack([img, info_bg])

            cv2.putText(img, f"ALPHA: {alpha:.1f} deg", (20, height + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(img, f"BETA: {beta:.1f} deg", (20, height + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(img, f"GAMMA: {gamma:.1f} deg", (200, height + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(img, f"GRIPPER: {gripper_angle:.1f} deg", (350, height + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 100, 0), 2)
            cv2.putText(img, f"Y: {Y_eff_cm:.1f}cm", (200, height + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(img, f"Z: {Z_eff_cm:.1f}cm", (350, height + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            reach_status = "REACHABLE" if self.check_reachability(Y_eff_cm, Z_eff_cm) else "UNREACHABLE"
            reach_color = (0, 255, 0) if self.check_reachability(Y_eff_cm, Z_eff_cm) else (0, 0, 255)
            cv2.putText(img, f"STATUS: {reach_status}", (20, height + 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, reach_color, 2)

            qt_img = self.convert_cv_qt(img)
            self.manipulator_label.setPixmap(qt_img)

        except Exception as e:
            print(f"Manipulator drawing error: {e}")

    def start_radius_calibration(self):
        global is_calibrating_radius
        if not is_calibrating_radius:
            is_calibrating_radius = True
            self.start_video_thread('radius_calibration')
            self.update_status('Radius calibration in progress...', 'warning')
            self.mode_label.setText('Radius Calibration')
            self.stop_calibration_btn.setVisible(True)

    def start_rotation_calibration(self):
        global is_calibrating_rotation
        if not is_calibrating_rotation:
            is_calibrating_rotation = True
            self.start_video_thread('rotation_calibration')
            self.update_status('Rotation calibration in progress...', 'warning')
            self.mode_label.setText('Rotation Calibration')
            self.stop_calibration_btn.setVisible(True)

    def start_angles_calculation(self):
        global is_calculating_angles
        if not is_calculating_angles:
            is_calculating_angles = True
            self.start_video_thread('angles_calculation')
            self.update_status('Angle calculation in progress...', 'warning')
            self.mode_label.setText('Angle Calculation')
            self.stop_calibration_btn.setVisible(True)

    def start_gripper_calibration(self):
        global is_calibrating_gripper
        if not is_calibrating_gripper:
            is_calibrating_gripper = True
            self.start_video_thread('gripper_calibration')
            self.update_status('Gripper calibration in progress...', 'warning')
            self.mode_label.setText('Gripper Calibration')
            self.stop_calibration_btn.setVisible(True)

    def set_min_distance(self):
        global thumb_pinky_min, thumb_pinky_distance
        thumb_pinky_min = thumb_pinky_distance
        self.update_status(f'Minimum distance set: {thumb_pinky_min:.1f} px', 'success')

    def set_max_distance(self):
        global thumb_pinky_max, thumb_pinky_distance
        thumb_pinky_max = thumb_pinky_distance
        self.update_status(f'Maximum distance set: {thumb_pinky_max:.1f} px', 'success')

    def stop_calibration(self):
        global is_calibrating_radius, is_calibrating_rotation, is_calculating_angles, is_calibrating_gripper
        is_calibrating_radius = False
        is_calibrating_rotation = False
        is_calculating_angles = False
        is_calibrating_gripper = False
        self.start_video_thread('idle')
        self.update_status('Calibration completed', 'success')
        self.mode_label.setText('Standby')
        self.stop_calibration_btn.setVisible(False)

    def stop_all_processes(self):
        global is_calibrating_radius, is_calibrating_rotation, is_calculating_angles, is_calibrating_gripper
        is_calibrating_radius = False
        is_calibrating_rotation = False
        is_calculating_angles = False
        is_calibrating_gripper = False
        self.start_video_thread('idle')
        self.update_status('All processes stopped', 'danger')
        self.mode_label.setText('Standby')
        self.stop_calibration_btn.setVisible(False)

    def on_gripper_slider_changed(self, value):
        global gripper_angle
        gripper_angle = value
        self.gripper_slider_label.setText(f"{value} deg")

    def send_gripper_only(self):
        if self.ser and self.ser.is_open:
            try:
                command = f"G,{gripper_angle:.1f}\n"
                self.ser.write(command.encode())
                self.send_status_label.showMessage("Gripper sent!", COLORS['success'])
                log_msg = f'Gripper angle sent: {gripper_angle:.1f} deg'
                self.update_status(log_msg, 'success')
                self.add_to_log(log_msg, "SUCCESS")
            except Exception as e:
                self.send_status_label.showMessage("Send error!", COLORS['danger'])
                error_msg = f'Gripper send error: {e}'
                self.update_status(error_msg, 'danger')
                self.add_to_log(error_msg, "ERROR")
        else:
            self.send_status_label.showMessage("Port not connected!", COLORS['danger'])
            error_msg = 'Failed to send gripper: COM port not connected'
            self.update_status(error_msg, 'danger')
            self.add_to_log(error_msg, "ERROR")

    def send_all_angles(self, silent=False):
        global alpha, beta, gamma, gripper_angle

        if self.ser and self.ser.is_open:
            try:
                command = f"{alpha:.1f},{beta:.1f},{gamma:.1f},{gripper_angle:.1f}\n"
                self.ser.write(command.encode())

                if not silent:
                    self.send_status_label.showMessage("All angles sent!", COLORS['success'])
                    log_msg = f"Angles sent: α={alpha:.1f}°, β={beta:.1f}°, γ={gamma:.1f}°, gripper={gripper_angle:.1f}°"
                    self.update_status(log_msg, 'success')
                    self.add_to_log(log_msg, "SUCCESS")
            except Exception as e:
                if not silent:
                    self.send_status_label.showMessage("Send error!", COLORS['danger'])
                    error_msg = f'Angle send error: {e}'
                    self.update_status(error_msg, 'danger')
                    self.add_to_log(error_msg, "ERROR")
        else:
            if not silent:
                self.send_status_label.showMessage("Port not connected!", COLORS['danger'])
                error_msg = 'Failed to send angles: COM port not connected'
                self.update_status(error_msg, 'danger')
                self.add_to_log(error_msg, "ERROR")

    def closeEvent(self, event):
        if self.video_thread and self.video_thread.isRunning():
            self.video_thread.stop()
            self.video_thread.wait()
        if self.ser and self.ser.is_open:
            self.ser.close()
        event.accept()


def main():
    app = QApplication(sys.argv)

    font = QFont("Segoe UI", 10)
    app.setFont(font)

    window = IndustrialRobotApp()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()