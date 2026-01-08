import sys
import os
import time

########################################
# 直接 import 你的 train_lmc1.py
# 假设它和本文件在同目录下
########################################
import train_lmc1

from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel, QVBoxLayout, QHBoxLayout,
    QFileDialog, QLineEdit, QProgressBar, QRadioButton, QButtonGroup,
    QMessageBox, QSlider
)
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt, QSize, QTimer, QPoint

############################################
# 一些可自定义常量，用于展示或保存
############################################

# 预测图会被 train_lmc1.py 的 test(...) 函数保存到 TMP_DIR + '/' + str(epoch)
# 例如 OurModel_LMC-cN-BCEDiceBou1e-4-KD(r1)/0/xxxxx.png
# 这里可以让用户选择 epoch 或者写死

TRAIN_EPOCHS = 5  # 举例：用户先试着只跑5个 epoch 做演示
TEST_EPOCH = -1   # 让 test(...) 写到 TMP_DIR + "/-1"

############################################
# 公用基础类: 统一背景、更改标题、无边框拖动
############################################
class BasePage(QWidget):
    def __init__(self, title="图像分析系统", hint_text="这是本页面的提示信息"):
        super().__init__()
        self.title_text = title
        self.hint_text = hint_text
        self.drag_position = QPoint()  # 用于拖拽无边框窗口

        # 无边框 + 设定较大默认尺寸
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.resize(1024, 768)
        self.setWindowTitle(self.title_text)

        # 背景图容器
        self.background_label = QLabel(self)
        self.background_label.setScaledContents(True)
        self.background_label.lower()

        # 主布局
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(5, 5, 5, 5)
        self.main_layout.setSpacing(10)

        # 顶部标题栏(标题 + 退出按钮)
        top_layout = QHBoxLayout()
        self.title_label = QLabel(self.title_text, self)
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setStyleSheet("font-size:24px; font-weight:bold;")
        top_layout.addStretch(1)
        top_layout.addWidget(self.title_label)
        top_layout.addStretch(1)

        self.exit_button = QPushButton("退出")
        self.exit_button.setStyleSheet("font-size:16px;")
        self.exit_button.clicked.connect(self.exitApp)
        top_layout.addWidget(self.exit_button, alignment=Qt.AlignRight)

        self.main_layout.addLayout(top_layout)

        # 提示标签
        self.hint_label = QLabel(self.hint_text, self)
        self.hint_label.setStyleSheet("color: gray; font-style: italic;")
        self.hint_label.setAlignment(Qt.AlignCenter)

    def setBackground(self, image_path):
        """在需要时自定义背景图"""
        pixmap = QPixmap(image_path)
        if not pixmap.isNull():
            self.background_label.setPixmap(pixmap)
            self.background_label.resize(self.size())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.background_label.pixmap():
            scaled_pixmap = self.background_label.pixmap().scaled(
                self.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation
            )
            self.background_label.setPixmap(scaled_pixmap)
            self.background_label.resize(self.size())

    def mousePressEvent(self, event):
        """记录无边框窗口拖拽起始位置"""
        if event.button() == Qt.LeftButton:
            self.drag_position = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        """拖拽移动无边框窗口"""
        if event.buttons() & Qt.LeftButton:
            self.move(event.globalPos() - self.drag_position)
            event.accept()

    def exitApp(self):
        """随时退出整个程序"""
        QApplication.quit()


############################################
# 欢迎页面
############################################
class WelcomePage(BasePage):
    def __init__(self):
        super().__init__(title="图像分析系统", hint_text="这是欢迎页面，点击“进入下一页”开始。")
        self.initUI()

    def initUI(self):
        self.button = QPushButton("进入下一页")
        self.button.setFixedSize(QSize(120, 50))
        self.button.setStyleSheet("font-size:18px; background-color:#87CEFA;")
        self.button.clicked.connect(self.gotoNextPage)

        layout = QVBoxLayout()
        layout.addStretch(1)
        layout.addWidget(self.button, alignment=Qt.AlignCenter)
        layout.addStretch(1)

        self.main_layout.addLayout(layout)
        self.main_layout.addWidget(self.hint_label, alignment=Qt.AlignCenter)

    def gotoNextPage(self):
        self.close()
        self.mode_page = ModeSelectionPage()
        self.mode_page.setGeometry(self.geometry())
        self.mode_page.show()


############################################
# 模式选择页面: 训练 or 测试
############################################
class ModeSelectionPage(BasePage):
    def __init__(self):
        super().__init__(title="图像分析系统", hint_text="在这里选择：训练或测试。")
        self.initUI()

    def initUI(self):
        self.train_button = QPushButton("训练")
        self.train_button.setFixedSize(QSize(120, 50))
        self.train_button.setStyleSheet("font-size:18px; background-color:#90EE90;")
        self.train_button.clicked.connect(self.gotoTrain)

        self.test_button = QPushButton("测试")
        self.test_button.setFixedSize(QSize(120, 50))
        self.test_button.setStyleSheet("font-size:18px; background-color:#FFA07A;")
        self.test_button.clicked.connect(self.gotoTest)

        layout = QVBoxLayout()
        layout.addStretch(1)
        layout.addWidget(self.train_button, alignment=Qt.AlignCenter)
        layout.addSpacing(20)
        layout.addWidget(self.test_button, alignment=Qt.AlignCenter)
        layout.addStretch(1)

        self.main_layout.addLayout(layout)

        back_btn = QPushButton("返回")
        back_btn.clicked.connect(self.goBack)
        self.main_layout.addWidget(back_btn, alignment=Qt.AlignLeft)

        self.main_layout.addWidget(self.hint_label, alignment=Qt.AlignCenter)

    def gotoTrain(self):
        self.close()
        self.train_page = TrainPage()
        self.train_page.setGeometry(self.geometry())
        self.train_page.show()

    def gotoTest(self):
        self.close()
        self.test_page = TestPage()
        self.test_page.setGeometry(self.geometry())
        self.test_page.show()

    def goBack(self):
        self.close()
        self.welcome_page = WelcomePage()
        self.welcome_page.setGeometry(self.geometry())
        self.welcome_page.show()


############################################
# 训练页面
# 这里我们真正 import train_lmc1 并调用其函数
############################################
class TrainPage(BasePage):
    def __init__(self):
        super().__init__(title="图像分析系统", hint_text="点击“开始训练”后，将调用 train_lmc1.py 内的 train/test 等函数。")
        self.initUI()

    def initUI(self):
        info_label = QLabel("可在此设置epoch数等超参数，然后开始训练。\n训练时将真正调用train_lmc1.py的train函数！")
        info_label.setAlignment(Qt.AlignCenter)

        self.epoch_edit = QLineEdit(str(TRAIN_EPOCHS))
        self.epoch_edit.setPlaceholderText("Epoch 数，例如 5")

        self.start_button = QPushButton("开始训练")
        self.start_button.setStyleSheet("background-color:#90EE90; font-size:16px;")
        self.start_button.clicked.connect(self.runTrain)

        self.output_label = QLabel("训练输出：\n")
        self.output_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.output_label.setStyleSheet("border:1px solid #ccc; padding:5px;")

        layout = QVBoxLayout()
        layout.addWidget(info_label)
        layout.addWidget(QLabel("Epoch数："))
        layout.addWidget(self.epoch_edit)
        layout.addWidget(self.start_button, alignment=Qt.AlignCenter)
        layout.addWidget(self.output_label)

        back_btn = QPushButton("返回")
        back_btn.clicked.connect(self.goBack)
        layout.addWidget(back_btn, alignment=Qt.AlignCenter)

        self.main_layout.addLayout(layout)
        self.main_layout.addWidget(self.hint_label, alignment=Qt.AlignCenter)

    def runTrain(self):
        """真正调用 train_lmc1.py 里的代码来训练"""
        try:
            epochs = int(self.epoch_edit.text().strip())
        except ValueError:
            QMessageBox.warning(self, "警告", "Epoch必须是整数")
            return

        # ---------- 以下逻辑：直接调用 train_lmc1 -----------
        # 1) 设置随机种子
        train_lmc1.seed_torch()

        # 2) 构建 dataset + dataloader (与 train_lmc1 __main__ 里的写法一致)
        if train_lmc1.mode == 'OurModel':
            train_dataset = train_lmc1.our_preheat_Loader(
                root=train_lmc1.dataset_dir, split="train",
                jitter_d=train_lmc1.jitter_d,
                jitter_p=train_lmc1.jitter_p,
                random_c=train_lmc1.random_c
            )
        else:
            # 这里是别的模式
            train_dataset = train_lmc1.preheat_Loader(root=train_lmc1.dataset_dir, split="train")

        train_loader = train_lmc1.DataLoader(
            train_dataset, batch_size=train_lmc1.batch_size,
            num_workers=1, drop_last=True, shuffle=True
        )

        # 3) 构建模型
        #   这里要保持与 train_lmc1 里的 if mode == 'OurModel': ...
        if train_lmc1.mode == 'OurModel':
            model = train_lmc1.model.self_net(
                block_0=train_lmc1.model_block0,
                block_1=train_lmc1.model_block1,
                block_2=train_lmc1.model_block2,
                channel=train_lmc1.channel
            )
        else:
            # ...其他模型
            model = train_lmc1.model.self_net(...)  # 根据情况

        model.cuda()

        # 4) 优化器 & scheduler
        optimizer = train_lmc1.torch.optim.Adam(params=model.parameters(), lr=train_lmc1.lr)
        scheduler = train_lmc1.torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=train_lmc1.sche_miles, gamma=train_lmc1.sche_gamma
        )

        # 5) 循环若干 epoch
        self.output_label.setText("开始训练...\n")
        for epoch in range(epochs):
            self.output_label.setText(self.output_label.text() + f"\nEpoch {epoch}开始...\n")
            self.output_label.repaint()

            # 这里真正调用 train_lmc1 里的 train_selfnet 或 train
            if train_lmc1.mode == 'OurModel':
                train_lmc1.train_selfnet(model, None, train_loader, optimizer, epoch, train_lmc1.batch_size)
            else:
                train_lmc1.train(model, train_loader, optimizer, epoch, train_lmc1.batch_size)

            # 更新 scheduler
            scheduler.step()

        self.output_label.setText(self.output_label.text() + f"\n训练结束，共执行 {epochs} 个epoch。\n")
        self.output_label.repaint()

        # 6) 用户决定是否保存最终模型
        reply = QMessageBox.question(
            self, "保存模型", "是否要保存最终模型参数到checkpoint？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if reply == QMessageBox.Yes:
            # 调用 train_lmc1.save(model, epochX)
            # 这里随便给个 epoch 号，比如999，标识是最终checkpoint
            final_epoch = 999
            train_lmc1.save(model, final_epoch)
            QMessageBox.information(self, "提示", f"已保存模型到 epoch-{final_epoch}-checkpoint.pth")
        else:
            QMessageBox.information(self, "提示", "未保存模型。")

    def goBack(self):
        self.close()
        self.mode_page = ModeSelectionPage()
        self.mode_page.setGeometry(self.geometry())
        self.mode_page.show()


############################################
# 测试页面
# 在这里我们也真正使用 train_lmc1.py 的 test(...) 函数
# 并展示其生成的图像
############################################
class TestPage(BasePage):
    def __init__(self):
        super().__init__(title="图像分析系统", hint_text="在这里执行测试: 调用train_lmc1.py的test函数并显示结果。")
        self.test_epoch = TEST_EPOCH  # 让其默认 -1
        self.image_paths = []
        self.current_index = -1
        self.switch_timer = None
        self.switch_progress_value = 0

        self.initUI()

    def initUI(self):
        info_label = QLabel("点击“开始测试”将调用 train_lmc1.py 的 test(...) 函数。测试完毕后可选择是否保存结果。")
        info_label.setAlignment(Qt.AlignCenter)

        self.epoch_edit = QLineEdit(str(self.test_epoch))
        self.epoch_edit.setPlaceholderText("测试保存到的epoch，如-1或10等")

        self.start_button = QPushButton("开始测试")
        self.start_button.setStyleSheet("background-color:#FFA07A; font-size:16px;")
        self.start_button.clicked.connect(self.runTest)

        self.status_label = QLabel("等待测试")
        self.status_label.setAlignment(Qt.AlignCenter)

        layout = QVBoxLayout()
        layout.addWidget(info_label)
        layout.addWidget(QLabel("请输入测试使用的epoch:"))
        layout.addWidget(self.epoch_edit)
        layout.addWidget(self.start_button, alignment=Qt.AlignCenter)
        layout.addWidget(self.status_label)

        # 查看结果图
        self.prev_btn = QPushButton("上一张")
        self.next_btn = QPushButton("下一张(2s延迟)")
        self.prev_btn.clicked.connect(self.showPrevImage)
        self.next_btn.clicked.connect(self.prepareNextImage)

        self.input_label = QLabel("输入图 / 效果图")
        self.input_label.setAlignment(Qt.AlignCenter)

        layout.addWidget(self.prev_btn, alignment=Qt.AlignCenter)
        layout.addWidget(self.next_btn, alignment=Qt.AlignCenter)
        layout.addWidget(self.input_label, alignment=Qt.AlignCenter)

        # 2秒进度条
        self.switch_progress_bar = QProgressBar()
        self.switch_progress_bar.hide()
        layout.addWidget(self.switch_progress_bar)

        back_btn = QPushButton("返回")
        back_btn.clicked.connect(self.goBack)
        layout.addWidget(back_btn, alignment=Qt.AlignCenter)

        self.main_layout.addLayout(layout)
        self.main_layout.addWidget(self.hint_label, alignment=Qt.AlignCenter)

    def runTest(self):
        """真正调用 train_lmc1.py 的 test(...) 流程"""
        try:
            epoch_val = int(self.epoch_edit.text().strip())
        except ValueError:
            QMessageBox.warning(self, "警告", "epoch必须是整数！")
            return
        self.test_epoch = epoch_val

        self.status_label.setText("正在执行测试，请稍候...")

        # 1) 重新加载数据
        #   在 train_lmc1 里 test(...) 也需要 test_loader
        #   需和 train_lmc1.py __main__ 逻辑一致
        if train_lmc1.mode == 'OurModel':
            test_dataset = train_lmc1.our_preheat_Loader(root=train_lmc1.dataset_dir, split="test")
        else:
            test_dataset = train_lmc1.preheat_Loader(root=train_lmc1.dataset_dir, split="test")
        test_loader = train_lmc1.DataLoader(
            test_dataset, batch_size=1, num_workers=1, drop_last=False, shuffle=False
        )

        # 2) 构建模型
        if train_lmc1.mode == 'OurModel':
            model = train_lmc1.model.self_net(
                block_0=train_lmc1.model_block0,
                block_1=train_lmc1.model_block1,
                block_2=train_lmc1.model_block2,
                channel=train_lmc1.channel
            )
        else:
            model = train_lmc1.model.self_net(...)

        model.cuda()

        # 如需要恢复某epoch checkpoint再测试，也可在这里加载
        # 这里演示不加载checkpoint, 直接随机
        # 若实际要加载最新模型，可自己写:
        # loaded_ckpt = torch.load(...)
        # model.load_state_dict(loaded_ckpt['state_dict'])

        # 3) 调用 test(...)
        #    该函数会将预测结果写到 TMP_DIR + f'/{epoch}'
        train_lmc1.test(model, test_loader, epoch=self.test_epoch)

        # 4) 用户选择是否保存(其实 test(...) 已经写文件了)
        #    你可以根据需求决定要不要再问一次
        reply = QMessageBox.question(
            self, "保存测试结果", f"测试完成, 结果已写到 {train_lmc1.TMP_DIR}/{self.test_epoch}\n保留这些结果吗？",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes
        )
        if reply == QMessageBox.No:
            # 用户不保存 => 我们可以把文件夹删除
            path_to_delete = os.path.join(train_lmc1.TMP_DIR, str(self.test_epoch))
            if os.path.exists(path_to_delete):
                for f in os.listdir(path_to_delete):
                    os.remove(os.path.join(path_to_delete, f))
                os.rmdir(path_to_delete)
            QMessageBox.information(self, "提示", "已删除测试结果")
            self.status_label.setText("测试已完成，结果删除。")
            return
        else:
            QMessageBox.information(self, "提示", f"已保留测试结果在 {train_lmc1.TMP_DIR}/{self.test_epoch}")
            self.status_label.setText("测试完成，结果已保留。")

        # 5) 读取 test(...) 生成的图像列表  => 让用户在UI里翻看
        #    test(...) 里是 cv2.imwrite(...) => .png
        results_folder = os.path.join(train_lmc1.TMP_DIR, str(self.test_epoch))
        exts = (".png", ".jpg", ".jpeg", ".bmp")
        files = sorted([
            os.path.join(results_folder, f)
            for f in os.listdir(results_folder)
            if os.path.splitext(f)[1].lower() in exts
        ])
        self.image_paths = files
        if not self.image_paths:
            QMessageBox.information(self, "提示", f"{results_folder} 下未找到图像文件")
            self.status_label.setText("无测试结果图像。")
        else:
            self.current_index = -1
            self.prepareNextImage()  # 第一次也执行 2s 延迟

    def showCurrentImage(self):
        if 0 <= self.current_index < len(self.image_paths):
            path = self.image_paths[self.current_index]
            pixmap = QPixmap(path)
            if pixmap.isNull():
                self.input_label.setText(f"无法加载图片: {path}")
            else:
                scaled_pix = pixmap.scaled(600, 600, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                self.input_label.setPixmap(scaled_pix)
        else:
            self.input_label.setText("无图片可显示")

    def showPrevImage(self):
        if self.current_index > 0:
            self.current_index -= 1
            self.showCurrentImage()
        else:
            QMessageBox.information(self, "提示", "已经是第一张图片！")

    def prepareNextImage(self):
        if self.current_index < len(self.image_paths) - 1:
            self.switch_progress_bar.setValue(0)
            self.switch_progress_bar.show()
            self.switch_progress_value = 0

            self.switch_timer = QTimer()
            self.switch_timer.timeout.connect(self.updateSwitchProgress)
            self.switch_timer.start(100)
        else:
            if self.current_index == -1:
                # 如果还没开始，但只有1张图
                if len(self.image_paths) == 1:
                    self.switch_progress_value = 0
                    self.switch_progress_bar.setValue(0)
                    self.switch_progress_bar.show()
                    self.switch_timer = QTimer()
                    self.switch_timer.timeout.connect(self.updateSwitchProgress)
                    self.switch_timer.start(100)
                else:
                    QMessageBox.information(self, "提示", "没有更多图片了！")
            else:
                QMessageBox.information(self, "提示", "没有更多图片了！")

    def updateSwitchProgress(self):
        self.switch_progress_value += 5
        self.switch_progress_bar.setValue(self.switch_progress_value)
        if self.switch_progress_value >= 100:
            self.switch_timer.stop()
            self.switch_progress_bar.hide()
            self.current_index += 1
            self.showCurrentImage()
            QMessageBox.information(self, "提示", "已加载下一张测试结果图！")

    def goBack(self):
        self.close()
        self.mode_page = ModeSelectionPage()
        self.mode_page.setGeometry(self.geometry())
        self.mode_page.show()

############################################
# 应用入口
############################################
if __name__ == "__main__":
    app = QApplication(sys.argv)

    welcome = WelcomePage()
    # 如需背景: welcome.setBackground("bg.jpg")

    welcome.show()
    sys.exit(app.exec_())
