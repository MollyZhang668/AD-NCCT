import os
from options.test_options import TestOptions
from models import create_model
from util.visualizer import Visualizer
from data.aligned_dataset import GetDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
import sys

# ori_dataroot = /mnt/nas/luoyande/AD_DATA/MTGA_DATA_TEST/
if __name__ == '__main__':
    # open(os.path.join(os.path.dirname(__file__), 'test.xlsx'), 'a').close()

    checkpoint_dir = r'.\checkpoints\aortas_pix2pix3d'
    save_impath = r'.\checkpoints\export_image'
    for file_name in os.listdir(checkpoint_dir):
        if file_name.endswith('_net_C.pth'):
            #checkpoint_name = file_name.replace('_net_C.pth', '')
            checkpoint_name = '150'
            print(f"Processing checkpoint: {checkpoint_name}")

            # 读取原本的parameter后再特定修改某项不知道为啥不行，总会保持默认项，索性在这里重新定义一遍parameter
            sys.argv = [
                'Test_modify_by_zrl.py',
                '--dataroot', r'J:\xiongfeng_data\Test_qingyuan',
                '--name', 'aortas_pix2pix3d',
                '--netC', 'CNN_3D',
                '--model', 'paired_pix2pix3d',
                '--netG', 'unet_256',
                '--dataset_mode', 'aligned',
                '--input_nc', '1',
                '--output_nc', '1',
                '--norm', 'batch',
                '--gpu_ids', '0',
                f'--test_checkpoint_root={checkpoint_name}'
            ]

            opt = TestOptions().parse()

            model = create_model(opt)
            model.setup(opt)
            model.eval()

            visualizer = Visualizer(opt)

            # 创建数据集
            internal_test_dataset = GetDataset(opt, dataset_state="Internal_Test")
            external_test_dataset = GetDataset(opt, dataset_state="External_Test")


            # 创建 DataLoader for validation dataset
            internal_test_dataloader = DataLoader(internal_test_dataset, batch_size=1, shuffle=False)
            external_test_dataloader = DataLoader(external_test_dataset, batch_size=1, shuffle=False)

            # 创建个三个list用于保存dataset的for循环里面输出的每个batch的预测概率、预测值、预测标签
            internal_test_prob_batch_list = []
            internal_test_pred_batch_list = []
            internal_test_label_batch_list = []

            external_test_prob_batch_list = []
            external_test_pred_batch_list = []
            external_test_label_batch_list = []


            internal_test_index_list = []
            external_test_index_list = []

            # 先进行内部测试的循环
            internal_test_ID_list = []
            internal_test_loss_list = []
            for i, data in enumerate(tqdm(internal_test_dataloader)):
                model.set_input(data)
                ID = data["A_paths"][0].split('/')[-1].split('_')[0]
                internal_test_ID_list.append(ID)

                # model.test()
                model.test_optimize_parameters()

                # model.get_current_losses()函数返回一系列的loss，包括['G_GAN', 'G_L1', 'G_CE', 'D_real', 'D_fake',  "C"]
                losses = model.get_current_losses()

                # model.get_current_prob_pred_label()函数返回在这个batch下的所有数据的预测概率、预测值、标签
                prob_batch_list, pred_batch_list, label_batch_list = model.get_current_prob_pred_label(threshold=0.08)

                # 每个batch输出的预测概率、预测值、预测标签保存进对应的列表里面
                internal_test_prob_batch_list += prob_batch_list
                internal_test_pred_batch_list += pred_batch_list
                internal_test_label_batch_list += label_batch_list

                # 将一些['G_GAN', 'G_L1', 'G_CE', 'D_real', 'D_fake',  "C"]指标也加进列表中
                internal_test_loss_list.append(losses)

            visualizer.test_save_as_xlsx("internal", internal_test_ID_list,
                                         internal_test_loss_list,
                                         internal_test_prob_batch_list,
                                         internal_test_pred_batch_list,
                                         internal_test_label_batch_list,checkpoint_name)

            # 外部测试的循环
            external_test_ID_list = []
            external_test_loss_list = []
            for i, data in enumerate(tqdm(external_test_dataloader)):
                model.set_input(data)
                ID = data["A_paths"][0].split('/')[-1].split('_')[0]
                external_test_ID_list.append(ID)

                # model.test()
                model.test_optimize_parameters()

                # model.get_current_losses()函数返回一系列的loss，包括['G_GAN', 'G_L1', 'G_CE', 'D_real', 'D_fake',  "C"]
                losses = model.get_current_losses()

                # model.get_current_prob_pred_label()函数返回在这个batch下的所有数据的预测概率、预测值、标签
                prob_batch_list, pred_batch_list, label_batch_list = model.get_current_prob_pred_label(threshold=0.08)

                # 每个batch输出的预测概率、预测值、预测标签保存进对应的列表里面
                external_test_prob_batch_list += prob_batch_list
                external_test_pred_batch_list += pred_batch_list
                external_test_label_batch_list += label_batch_list

                # 将一些['G_GAN', 'G_L1', 'G_CE', 'D_real', 'D_fake',  "C"]指标也加进列表中
                external_test_loss_list.append(losses)

            visualizer.test_save_as_xlsx("external", external_test_ID_list,
                                         external_test_loss_list,
                                         external_test_prob_batch_list,
                                         external_test_pred_batch_list,
                                         external_test_label_batch_list, checkpoint_name)

        exit(0)