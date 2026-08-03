import os.path
from data.image_folder import make_dataset, make_labelset
import random
import torch.utils.data as data
import torch
import numpy as np
import SimpleITK as sitk
from scipy.ndimage.interpolation import rotate


def max_min_norm(arr, min_value, max_value):
    arr_std = (arr - np.amin(arr)) / (np.amax(arr) - np.amin(arr))
    arr_scaled = arr_std * (max_value - min_value) + min_value
    return arr_scaled


def Crop_HU(arr, Min, Max):
    arr[arr < Min] = Min
    arr[arr > Max] = Max
    return arr


def image_augmentation_3d(image, label):

    I = image[:, :, :]
    G = label[:, :, :]
    #K = contrast[:, :, ]

    angle = random.uniform(-10, 10)
    Num = random.sample(range(3), 1)

    if Num == 0:
        I = rotate(I, angle, mode='nearest', axes=(0, 1), reshape=False)
        G = rotate(G, angle, mode='nearest', axes=(0, 1), reshape=False)
        #K = rotate(K, angle, mode='nearest', axes=(0, 1), reshape=False)
    elif Num == 1:
        I = rotate(I, angle, mode='nearest', axes=(1, 2), reshape=False)
        G = rotate(G, angle, mode='nearest', axes=(1, 2), reshape=False)
        #K = rotate(K, angle, mode='nearest', axes=(1, 2), reshape=False)
    elif Num == 2:
        I = rotate(I, angle, mode='nearest', axes=(0, 2), reshape=False)
        G = rotate(G, angle, mode='nearest', axes=(0, 2), reshape=False)
        #K = rotate(K, angle, mode='nearest', axes=(0, 2), reshape=False)

    return I, G  # {'volume': image, 'mask': label_new}

def gamma_correction(image,gamma):
    """伽马矫正，gamma<1在增加亮度，>1降低亮度"""
    corrected = np.power(image,gamma)
    return corrected

def add_salt_and_pepper_noise(image, prob=0.01):
    """添加椒盐噪声"""
    noisy_image = image.copy()
    salt_pepper = np.random.choice([0, 1, 2], size=image.shape, p=[prob / 2, prob / 2, 1 - prob])
    noisy_image[salt_pepper == 0] = 0 # 盐
    noisy_image[salt_pepper == 1] = 1 # 椒
    return noisy_image

def augment_image(image):
    if np.random.rand()<0.5:
        image = gamma_correction(image,gamma=np.random.uniform(0.8,1.2))
    """if np.random.rand()<0.5:
        image = add_salt_and_pepper_noise(image,prob=np.random.uniform(0.01,0.05))"""

    return image

class GetDataset(data.Dataset):

    def __init__(self, opt, dataset_state):

        #通过dataset_state这个数据集状态获得不同的数据集
        if dataset_state == "Train":
            self.dataset_state = dataset_state
            self.opt = opt
            self.root = opt.dataroot
            self.dir_A = os.path.join(opt.dataroot,'trainA')
            self.dir_B = os.path.join(opt.dataroot,'trainB')
            #self.dir_C = os.path.join(opt.dataroot,'trainC')

            self.csv_path = os.path.join(opt.dataroot, 'train.csv')

        elif dataset_state == "Val":

            self.dataset_state = dataset_state
            self.opt = opt
            self.root = opt.dataroot
            self.dir_A = os.path.join(opt.dataroot,'valA')
            self.dir_B = os.path.join(opt.dataroot,'valB')
            #self.dir_C = os.path.join(opt.dataroot,'valC')

            self.csv_path = os.path.join(opt.dataroot, 'val.csv')

        elif dataset_state == "Internal_Test":

            self.dataset_state = dataset_state
            self.opt = opt
            self.root = opt.dataroot
            self.dir_A = os.path.join(opt.dataroot,'internalA')
            self.dir_B = os.path.join(opt.dataroot,'internalB')
            #self.dir_C = os.path.join(opt.dataroot,'internalC')

            self.csv_path = os.path.join(opt.dataroot, 'internal_test.csv')

        elif dataset_state == "External_Test":

            self.dataset_state = dataset_state
            self.opt = opt
            self.root = opt.dataroot
            self.dir_A = os.path.join(opt.dataroot,'externalA')
            self.dir_B = os.path.join(opt.dataroot,'externalB')
            #self.dir_C = os.path.join(opt.dataroot,'externalC')

            self.csv_path = os.path.join(opt.dataroot, 'external_test.csv')

        else:
            print("未设置数据集状态")

        self.A_paths = make_dataset(self.dir_A)
        self.B_paths = make_dataset(self.dir_B)
        #self.C_paths = make_dataset(self.dir_C)
        self.labels = []

        patients, labels = make_labelset(self.csv_path, self.dir_A)
        labels = list(map(int, labels))
        #print(labels)
        self.A_paths = sorted(self.A_paths)

        for ap in self.A_paths:
            for i in range(len(patients)):
                # print("ap:",ap)
                # print("patients[i]:",patients[i])
                if patients[i] == ap:
                    # print("match")
                    self.labels.append(labels[i])

        #print(len(self.labels))
        #print(len(self.A_paths))
        #print("len(self.A_paths): ",len(self.A_paths),"len(self.labels) :",len(self.labels))

        assert len(self.A_paths) == len(self.labels), (
            f"A_paths 长度与 labels 不匹配: "
            f"A_paths={len(self.A_paths)}, labels={len(self.labels)}"
        )

        self.B_paths = sorted(self.B_paths)
        #self.C_paths = sorted(self.C_paths)
        self.A_size = len(self.A_paths)
        self.B_size = len(self.B_paths)
        #self.C_size = len(self.C_paths)

        if not (self.A_size == self.B_size):
            raise ValueError(
                f"文件夹内文件数量不一致：\n"
                f"A 文件夹: {self.A_size} 个文件\n"
                f"B 文件夹: {self.B_size} 个文件\n"
                f"请确保三个文件夹内的文件数量一致！"
            )


    def __getitem__(self, index):
        A_path = self.A_paths[index % self.A_size]#这个self.A_paths存入了所有的A数据的路径
        B_path = self.B_paths[index % self.B_size]
        #C_path = self.C_paths[index % self.C_size]
        L = self.labels[index % self.A_size]
        # 'nii.gz' in A_path:  # Very hacky 2d/3d npy load  TODO: proper data loading/normalization
        a_itk = sitk.ReadImage(A_path)
        b_itk = sitk.ReadImage(B_path)
        #c_itk = sitk.ReadImage(C_path)

        A_img = sitk.GetArrayFromImage(a_itk)  # aorta non-contrast
        B_img = sitk.GetArrayFromImage(b_itk)  # aorta cta
        #C_img = sitk.GetArrayFromImage(c_itk)  # aorta seg


        if self.dataset_state == "Train":
            A_img, B_img = image_augmentation_3d(A_img, B_img) #这里的增强是做一些旋转的增强

        # A_img = max_min_norm(A_img, 0, 1)
        #A_img = augment_image(A_img)
        A_img = Crop_HU(A_img, 0, 200)
        B_img = Crop_HU(B_img, 0, 800)

        A_img = max_min_norm(A_img, 0, 1)
        B_img = max_min_norm(B_img, 0, 1)
        #C_img = max_min_norm(C_img, 0, 1)

          # if opt.isTrain
        if len(A_img.shape) == 3:
            A = torch.from_numpy(A_img).unsqueeze(0).float()
            B = torch.from_numpy(B_img).unsqueeze(0).float()
            #C = torch.from_numpy(C_img).unsqueeze(0).float()
            #print("Shape of C:", C.shape)
            #print("Shape of B:", B.shape)
            #B = torch.cat([C, B])

        else:
            raise NotImplementedError('Unknown number of data dimensions:', A_img.shape)

        return {'A': A, 'B': B, 'L': L,
                'A_paths': A_path, 'B_paths': B_path}

    def __len__(self):
        return len(self.A_paths)

if __name__ == '__main__':
    # 读取nii.gz文件
    image_path = r"G:\luoyande\MTGA_DATA\test_original_image\32822_plain.nii.gz"
    label_path = r"G:\luoyande\MTGA_DATA\test_original_image\149150_plain.nii.gz"
    contrast_path = r"G:\luoyande\MTGA_DATA\test_original_image\163348_plain.nii.gz"

    # 使用SimpleITK读取图像
    image = sitk.ReadImage(image_path)
    label = sitk.ReadImage(label_path)
    contrast = sitk.ReadImage(contrast_path)

    # 提取array数据
    image_array = sitk.GetArrayFromImage(image)
    label_array = sitk.GetArrayFromImage(label)
    contrast_array = sitk.GetArrayFromImage(contrast)

    # 数据增强
    augmented_image_array, augmented_label_array, augmented_contrast_array = image_augmentation_3d(
        image_array, label_array, contrast_array
    )

    # 将增强后的array转换回SimpleITK格式
    augmented_image = sitk.GetImageFromArray(augmented_image_array)
    augmented_label = sitk.GetImageFromArray(augmented_label_array)
    augmented_contrast = sitk.GetImageFromArray(augmented_contrast_array)

    # 保留原始的spacing、origin和direction
    augmented_image.SetSpacing(image.GetSpacing())
    augmented_image.SetOrigin(image.GetOrigin())
    augmented_image.SetDirection(image.GetDirection())

    augmented_label.SetSpacing(label.GetSpacing())
    augmented_label.SetOrigin(label.GetOrigin())
    augmented_label.SetDirection(label.GetDirection())

    augmented_contrast.SetSpacing(contrast.GetSpacing())
    augmented_contrast.SetOrigin(contrast.GetOrigin())
    augmented_contrast.SetDirection(contrast.GetDirection())

    # 保存增强后的图像（可选）
    sitk.WriteImage(augmented_image, r"G:\luoyande\MTGA_DATA\test_augmentation_image\32822_plain.nii.gz")
    sitk.WriteImage(augmented_label, r"G:\luoyande\MTGA_DATA\test_augmentation_image\149150_plain.nii.gz")
    sitk.WriteImage(augmented_contrast, r"G:\luoyande\MTGA_DATA\test_augmentation_image\163348_plain.nii.gz")
