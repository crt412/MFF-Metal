from torch.utils import data
import os
from os.path import join
import numpy as np
import cv2
import random
from torchvision import transforms as transforms
from PIL import Image
import torch
import re
from collections import Counter


def one_hot(labels, num_classes=-1):
    if num_classes == -1:
        num_classes = int(labels.max()) + 1
    one_hot_tensor = torch.zeros(labels.size() + (num_classes,), dtype=torch.int64)
    one_hot_tensor.scatter_(-1, labels.unsqueeze(-1).to(torch.int64), 1)
    return one_hot_tensor

def get_one_hot(labels, num_classes=-1):
    """用于分割网络的one hot"""
    labels = torch.as_tensor(labels)
    ones = one_hot(labels, num_classes)
    return ones.view(*labels.size(), num_classes)


class our_preheat_Loader(data.Dataset):
    def __init__(self, root='..', split='train', jitter_d = 0.5, jitter_p = 0.5, random_c = 0.2):
        self.dir = root
        self.train = False
        if split == 'train':
            self.img_list = os.listdir(root + '/images/training')
            self.img_dir = root + '/images/training'
            self.train = True
        elif split == 'test':
            self.img_list = os.listdir(root + '/images/test')
            self.img_dir = root + '/images/test'
        random.shuffle(self.img_list)

        color_jitter = transforms.ColorJitter(0.8 * jitter_d, 0.8 * jitter_d, 0.8 * jitter_d, 0.2 * jitter_d)
        rnd_color_jitter = transforms.RandomApply([color_jitter], p=jitter_p)
        self.random_c = random_c
        self.train_transform = transforms.Compose([
            transforms.ToPILImage(),
            rnd_color_jitter,
            transforms.ToTensor(),
            transforms.Normalize((0.49139968, 0.48215841, 0.44653091),
                                 (0.24703223, 0.24348513, 0.26158784))])
        self.test_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize((0.49139968, 0.48215841, 0.44653091),
                                 (0.24703223, 0.24348513, 0.26158784))])
    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        ##
        img_file = self.img_list[index]
        gt_file = img_file.replace('.jpg','.png')
        bou_file = img_file.replace('.jpg','.npy')
        # pil_image = Image.open(join(self.img_dir, img_file))
        # 对图像进行预处理
        #process_grayscale_images(join(self.img_dir, img_file))
        #preprocessed_image = join(self.img_dir, img_file)
        #image = Image.open(preprocessed_image).convert('RGB')
        image = Image.open(join(self.img_dir, img_file)).convert('RGB')
        image = np.array(image)
        gt = np.array(cv2.imread(self.img_dir.replace('images','annotations') + '/' + gt_file, 0), dtype=int)
        if self.train:
            r1 = 1 - random.uniform(0, self.random_c)
            r2 = 1 - random.uniform(0, self.random_c)
            r3 = random.uniform(0, 1 - r1)
            r4 = random.uniform(0, 1 - r2)
            label_bou = np.load(self.img_dir.replace('images', 'annotations').replace('training', 'boundary') + '/' + bou_file)
            label_bou = torch.tensor(label_bou)
            image = self.train_transform(image)
            gt_new = get_one_hot(gt, num_classes=4)
            gt_new = gt_new.permute(2, 0, 1).float()
            rot_k = random.randint(1, 4)
            filp = random.randint(1, 2)
            if filp == 1:
                image = torch.flip(image, dims=[1])
                gt_new = torch.flip(gt_new, dims=[1])
                label_bou = torch.flip(label_bou, dims=[1])
            image = torch.rot90(image, k=rot_k, dims=[1, 2])
            gt_new = torch.rot90(gt_new, k=rot_k, dims=[1, 2])
            label_bou = torch.rot90(label_bou, k=rot_k, dims=[1, 2])
            _, h, w = image.shape
            image = image[:, int(r3 * h):int(r3 * h + r1 * h), int(r4 * w):int(r4 * w + r2 * w)]
            image = transforms.Resize([h, w])(image)
            gt_new = gt_new[:, int(r3 * h):int(r3 * h + r1 * h), int(r4 * w):int(r4 * w + r2 * w)]
            gt_new = transforms.Resize([h, w])(gt_new)
            label_bou = label_bou[:, int(r3 * h):int(r3 * h + r1 * h), int(r4 * w):int(r4 * w + r2 * w)]
            label_bou = transforms.Resize([h, w])(label_bou)
            return image, gt_new, label_bou, img_file.split('.')[0].split('/')[-1]
        else:
            image = self.test_transform(image)
            gt_new = get_one_hot(gt, num_classes=4)
            gt_new = gt_new.permute(2, 0, 1).float()
            return image, gt_new, img_file.split('.')[0].split('/')[-1]


def is_image_file(filename):
    # 定义一个正则表达式来匹配图像文件的扩展名
    image_extensions = re.compile(r'\.(png|jpg|jpeg|bmp|tiff?)$', re.IGNORECASE)
    return bool(image_extensions.search(filename))


def is_valid_filename(filename, start=604, end=1432, width=6, zero_padded=True):
    # 提取文件名中的数字部分，考虑零填充
    if zero_padded:
        num_str = filename.zfill(width)[:width].strip().replace('_', '')
    else:
        num_str = ''.join(re.findall(r'\d+', filename))

    # 将数字部分转换为整数（如果可能）
    try:
        num = int(num_str)
    except ValueError:
        return False

    # 检查数字是否在指定范围内
    return start <= num <= end

class our_preheat_Loader_noaug(data.Dataset):
    def __init__(self, root='..', split='training', jitter_d = 0.5, jitter_p = 0.5, random_c = 0.2):
        self.dir = root
        self.train = False
        jitter_d = 0
        jitter_p = 0
        random_c = 0
        if split == 'training':
            self.img_list = os.listdir(root + '/images/training')
            self.img_dir = root + '/images/training'
            self.train = True
        elif split == 'test':
            self.img_list = os.listdir(root + '/images/test')
            self.img_dir = root + '/images/test'
        random.shuffle(self.img_list)

        color_jitter = transforms.ColorJitter(0.8 * jitter_d, 0.8 * jitter_d, 0.8 * jitter_d, 0.2 * jitter_d)
        rnd_color_jitter = transforms.RandomApply([color_jitter], p=jitter_p)
        self.random_c = random_c
        self.train_transform = transforms.Compose([
            transforms.ToPILImage(),
            rnd_color_jitter,
            transforms.ToTensor(),
            transforms.Normalize((0.49139968, 0.48215841, 0.44653091),
                                 (0.24703223, 0.24348513, 0.26158784))])
        self.test_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
            transforms.Normalize((0.49139968, 0.48215841, 0.44653091),
                                 (0.24703223, 0.24348513, 0.26158784))])
    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        img_file = self.img_list[index]
        gt_file = img_file.replace('.jpg','.png')
        bou_file = img_file.replace('.jpg','.npy')
        image = Image.open(join(self.img_dir, img_file)).convert('RGB')
        image = np.array(image)
        gt = np.array(cv2.imread(self.img_dir.replace('images','annotations') + '/' + gt_file, 0), dtype=int)
        if self.train:
            r1 = 1 - random.uniform(0, self.random_c)
            r2 = 1 - random.uniform(0, self.random_c)
            r3 = random.uniform(0, 1 - r1)
            r4 = random.uniform(0, 1 - r2)
            label_bou = np.load(self.img_dir.replace('images', 'annotations').replace('training', 'boundary') + '/' + bou_file)
            label_bou = torch.tensor(label_bou)
            image = self.train_transform(image)
            gt_new = get_one_hot(gt, num_classes=4)
            gt_new = gt_new.permute(2, 0, 1).float()
            _, h, w = image.shape
            image = image[:, int(r3 * h):int(r3 * h + r1 * h), int(r4 * w):int(r4 * w + r2 * w)]
            image = transforms.Resize([h, w])(image)
            gt_new = gt_new[:, int(r3 * h):int(r3 * h + r1 * h), int(r4 * w):int(r4 * w + r2 * w)]
            gt_new = transforms.Resize([h, w])(gt_new)
            label_bou = label_bou[:, int(r3 * h):int(r3 * h + r1 * h), int(r4 * w):int(r4 * w + r2 * w)]
            label_bou = transforms.Resize([h, w])(label_bou)
            return image, gt_new, label_bou, img_file.split('.')[0].split('/')[-1]
        else:
            image = self.test_transform(image)
            gt_new = get_one_hot(gt, num_classes=4)
            gt_new = gt_new.permute(2, 0, 1).float()
            return image, gt_new, img_file.split('.')[0].split('/')[-1]

def process_grayscale_images(input_path):
    with Image.open(input_path) as img:
        # 检查图像是否为灰度图（模式为'L'）
        if img.mode == 'L':
            # 获取图像的像素数据
            pixels = img.load()

            # 创建一个新的相同大小的图像对象用于保存处理后的数据
            new_img = Image.new('L', img.size)
            new_pixels = new_img.load()

            # 遍历每个像素点并进行处理
            width, height = img.size
            satisfying_pixel_count=0
            for x in range(width):
                for y in range(height):
                    old_pixel = pixels[x, y]
                    if old_pixel == 0:
                        satisfying_pixel_count += 1

            if satisfying_pixel_count > 500:
                for x in range(width):
                    for y in range(height):
                        old_pixel = pixels[x, y]
                        if  old_pixel >= 240 or old_pixel <= 15:
                            neighbors = []
                            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
                                nx, ny = x + dx, y + dy
                                if 0 <= nx < width and 0 <= ny < height:
                                    neighbors.append(pixels[nx, ny])

                            counter = Counter(neighbors)
                            neighbor_avg = int(sum(neighbors) / len(neighbors))

                            has_high_value = (240 <= pixel <= 255 for pixel in neighbors)
                            has_low_value = (0 <= pixel <= 15 for pixel in neighbors)

                            if has_high_value and counter[has_high_value] >= 2:
                                new_pixels[x, y] = old_pixel
                            if has_high_value and counter[has_high_value] < 2:
                                new_pixels[x, y] = neighbor_avg
                            if has_low_value and counter[has_low_value] >= 6:
                                new_pixels[x, y] = old_pixel
                            if has_low_value and counter[has_low_value] < 6:
                                new_pixels[x, y] = neighbor_avg

                        else:
                            new_pixels[x, y] = old_pixel

                        # output_path = os.path.join(output_folder, filename)

                        # 保存处理后的图像
                new_img =new_img.save(input_path)
                return input_path
            
            
