import numpy as np
import os
import ntpath
import time
from . import util
from . import html
import SimpleITK as sitk
from collections import defaultdict,OrderedDict
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix, precision_score, recall_score, f1_score
import pandas as pd
import matplotlib.pyplot as plt
import openpyxl

def calculate_metrics(prob, pred, label):
    """
    Calculate metrics including Accuracy, AUC, Sensitivity, Specificity, FN, FP, F1, Precision, TP, and TN.

    Args:
        prob (list): List of predicted probabilities.
        pred (list): List of predicted values (binary: 0 or 1).
        label (list): List of ground truth labels (binary: 0 or 1).

    Returns:
        dict: A dictionary containing the calculated metrics.
    """
    # Confusion matrix components
    tn, fp, fn, tp = confusion_matrix(label, pred).ravel()

    # Metrics calculations
    accuracy = accuracy_score(label, pred)
    auc = roc_auc_score(label, prob) if len(set(label)) > 1 else float('nan')
    sensitivity = tp / (tp + fn) if tp + fn != 0 else 0
    specificity = tn / (tn + fp) if tn + fp != 0 else 0
    precision = precision_score(label, pred)
    f1 = f1_score(label, pred)

    # Metrics dictionary
    metrics = {
        'Accuracy': accuracy,
        'AUC': auc,
        'Sensitivity': sensitivity,
        'Specificity': specificity,
        'Precision': precision,
        'F1': f1,
        'False Negatives': fn,
        'False Positives': fp,
        'True Positives': tp,
        'True Negatives': tn
    }

    return metrics


def update_message(message, train_or_val,epoch, avg_loss_dict, index_dict):
    """
    Update a message string to include epoch, avg_loss_dict, and index_dict values
    in the desired format.

    Args:
        message (str): Initial message string.
        epoch (int): Epoch number.
        avg_loss_dict (dict): Dictionary containing average loss values.
        index_dict (dict): Dictionary containing index values.

    Returns:
        str: Updated message string in the desired format.
    """
    # Start with the desired prefix
    if train_or_val == "train":
        message = f"[epoch {epoch} train index] : "
    if train_or_val == "val":
        message = f"[epoch {epoch} val index] : "


    # Append avg_loss_dict values
    for key, value in avg_loss_dict.items():
        message += f"{key}: {value:.4f} "

    # Append index_dict values
    for key, value in index_dict.items():
        if isinstance(value, float):
            message += f"{key}: {value:.6f} "  # Format floats with 6 decimal places
        else:
            message += f"{key}: {value} "  # Format integers directly

    # Remove trailing space and return
    return message.strip()



# save image to the disk
def save_images(webpage, visuals, image_path, predicted_label_prob, predicted_label_index, true_label):
    image_dir = webpage.get_image_dir()
    print("image_dir :" ,image_dir)
    short_path = ntpath.basename(image_path[0])
    print("short_path: ", short_path)
    name = short_path.split(".")[0]
    print("name :",name)

    for label, im_data in visuals.items():  # visit dict{label: im_data}
        if label == 'Pred_label_prob':  # for ROC
            im_pre = im_data.data.cpu().float().numpy()
            im_pre = np.squeeze(im_pre)
            predicted_label_prob.append(im_pre)
        if label == 'Pred_label_index':
            im_pre = im_data.data.cpu().float().numpy()
            im_pre = np.squeeze(im_pre)
            im_pre = int(im_pre)
            print('pre', im_pre)
            predicted_label_index.append(im_pre)
        elif label == 'real_label':
            im_real = im_data.data.cpu().float().numpy()
            im_real = np.squeeze(im_real)
            im_real = int(im_real)
            print('real', im_real)
            true_label.append(im_real)
        elif label == 'fake_B':
            im = im_data.data.cpu().float().numpy()
            im = np.squeeze(im)
            im_cta = im[1, :, :, :]
            im_seg = im[0, :, :, :]
            im_seg += 1

            cta_name = '%s_%s' % (name, label + '_CTA.nii.gz')
            cta_path = os.path.join(image_dir, cta_name)

            out_cta = sitk.GetImageFromArray(im_cta)
            sitk.WriteImage(out_cta, cta_path)

            seg_name = '%s_%s' % (name, label + '_SEG.nii.gz')
            seg_path = os.path.join(image_dir, seg_name)

            out_seg = sitk.GetImageFromArray(im_seg)
            sitk.WriteImage(out_seg, seg_path)




class Visualizer():
    def __init__(self, opt):
        self.display_id = opt.display_id
        self.use_html = opt.isTrain and not opt.no_html
        self.win_size = opt.display_winsize
        self.name = opt.name
        self.opt = opt
        self.saved = False
        if self.display_id > 0:
            import visdom
            self.ncols = opt.display_ncols
            self.vis = visdom.Visdom(server=opt.display_server, port=opt.display_port, env=opt.display_env, raise_exceptions=True)

        if self.use_html:
            self.web_dir = os.path.join(opt.checkpoints_dir, opt.name, 'web')
            self.img_dir = os.path.join(self.web_dir, 'images')
            print('create web directory %s...' % self.web_dir)
            util.mkdirs([self.web_dir, self.img_dir])
        self.log_name = os.path.join(opt.checkpoints_dir, opt.name, 'loss_log.txt')
        self.train_val_xlsx_name = os.path.join(opt.checkpoints_dir, opt.name, 'train_val.xlsx')
        self.test_save_slxs_root = os.path.join(opt.checkpoints_dir, opt.name)
        self.train_val_index_plot = opt.plot_dir
        with open(self.log_name, "a") as log_file:
            now = time.strftime("%c")
            log_file.write('================ Training Loss (%s) ================\n' % now)

    def reset(self):
        self.saved = False

    def throw_visdom_connection_error(self):
        print('\n\nCould not connect to Visdom server (https://github.com/facebookresearch/visdom) for displaying training progress.\nYou can suppress connection to Visdom using the option --display_id -1. To install visdom, run \n$ pip install visdom\n, and start the server by \n$ python -m visdom.server.\n\n')
        exit(1)

    def save_real_fake_images(self, save_root, ID, visuals):
        """
        保存 real_A, fake_B, real_B 到 nii.gz
        Args:
            save_root (str): 保存的根目录
            ID (str): 样本ID（文件名前缀）
            visuals (dict): 当前batch的visuals字典
        """
        os.makedirs(save_root, exist_ok=True)

        for label in ['real_A', 'fake_B', 'real_B']:
            if label in visuals:
                im_data = visuals[label].data.cpu().float().numpy()
                im_data = np.squeeze(im_data)

                # 假设通道维度在最前面 (C, D, H, W)，如果没有通道可以直接保存
                if im_data.ndim == 4 and im_data.shape[0] > 1:
                    # 如果有多个通道，可以分开保存
                    for c in range(im_data.shape[0]):
                        out = sitk.GetImageFromArray(im_data[c])
                        save_path = os.path.join(save_root, f"{ID}_{label}_ch{c}.nii.gz")
                        sitk.WriteImage(out, save_path)
                else:
                    out = sitk.GetImageFromArray(im_data)
                    save_path = os.path.join(save_root, f"{ID}_{label}.nii.gz")
                    sitk.WriteImage(out, save_path)

    # |visuals|: dictionary of images to display or save
    def display_current_results(self, visuals, epoch, save_result):
        if self.display_id > 0:  # show images in the browser
            ncols = self.ncols
            if ncols > 0:
                ncols = min(ncols, len(visuals))
                h, w = next(iter(visuals.values())).shape[:2]
                table_css = """<style>
                        table {border-collapse: separate; border-spacing:4px; white-space:nowrap; text-align:center}
                        table td {width: %dpx; height: %dpx; padding: 4px; outline: 4px solid black}
                        </style>""" % (w, h)
                title = self.name
                label_html = ''
                label_html_row = ''
                images = []
                idx = 0
                for label, image in visuals.items():
                    image_numpy = util.tensor2im(image)
                    label_html_row += '<td>%s</td>' % label
                    images.append(image_numpy.transpose([2, 0, 1]))
                    idx += 1
                    if idx % ncols == 0:
                        label_html += '<tr>%s</tr>' % label_html_row
                        label_html_row = ''
                white_image = np.ones_like(image_numpy.transpose([2, 0, 1])) * 255
                while idx % ncols != 0:
                    images.append(white_image)
                    label_html_row += '<td></td>'
                    idx += 1
                if label_html_row != '':
                    label_html += '<tr>%s</tr>' % label_html_row
                # pane col = image row
                try:
                    self.vis.images(images, nrow=ncols, win=self.display_id + 1,
                                    padding=2, opts=dict(title=title + ' images'))
                    label_html = '<table>%s</table>' % label_html
                    self.vis.text(table_css + label_html, win=self.display_id + 2,
                                  opts=dict(title=title + ' labels'))
                except ConnectionError:
                    self.throw_visdom_connection_error()

            else:
                idx = 1
                for label, image in visuals.items():
                    image_numpy = util.tensor2im(image)
                    self.vis.image(image_numpy.transpose([2, 0, 1]), opts=dict(title=label),
                                   win=self.display_id + idx)
                    idx += 1

        if self.use_html and (save_result or not self.saved):  # save images to a html file
            self.saved = True
            for label, image in visuals.items():
                image_numpy = util.tensor2im(image)
                img_path = os.path.join(self.img_dir, 'epoch%.3d_%s.png' % (epoch, label))
                util.save_image(image_numpy, img_path)
            # update website
            webpage = html.HTML(self.web_dir, 'Experiment name = %s' % self.name, reflesh=1)
            for n in range(epoch, 0, -1):
                webpage.add_header('epoch [%d]' % n)
                ims, txts, links = [], [], []

                for label, image_numpy in visuals.items():
                    image_numpy = util.tensor2im(image)
                    img_path = 'epoch%.3d_%s.png' % (n, label)
                    ims.append(img_path)
                    txts.append(label)
                    links.append(img_path)
                webpage.add_images(ims, txts, links, width=self.win_size)
            webpage.save()

    # losses: dictionary of error labels and values

    def plot_current_losses(self, epoch, counter_ratio, opt, losses):
        if not hasattr(self, 'plot_data'):
            self.plot_data = {'X': [], 'Y': [], 'legend': list(losses.keys())}
        self.plot_data['X'].append(epoch + counter_ratio)
        self.plot_data['Y'].append([losses[k] for k in self.plot_data['legend']])
        try:
            self.vis.line(
                X=np.stack([np.array(self.plot_data['X'])] * len(self.plot_data['legend']), 1),
                Y=np.array(self.plot_data['Y']),
                opts={
                    'title': self.name + ' loss over time',
                    'legend': self.plot_data['legend'],
                    'xlabel': 'epoch',
                    'ylabel': 'loss'},
                win=self.display_id)
        except ConnectionError:
            self.throw_visdom_connection_error()

    # losses: same format as |losses| of plot_current_losses
    def print_current_index_indicator(self, train_or_val ,epoch ,  epoch_loss_ordered_dict_list, epoch_prob_batch_list\
                    , epoch_pred_batch_list, epoch_label_batch_list):

        # 初始化存储总和和计数的字典
        sum_dict = defaultdict(float)
        count = 0

        # 遍历 olist，累计键的值
        for od in epoch_loss_ordered_dict_list:
            for key in ['G_GAN', 'G_L1', 'G_CE', 'D_real', 'D_fake', 'C']:
                sum_dict[key] += od[key]
            count += 1

        # 计算平均值
        avg_loss_dict = {key: value / count for key, value in sum_dict.items()}
        index_dict = calculate_metrics(epoch_prob_batch_list, epoch_pred_batch_list, epoch_label_batch_list)

        #变成以一个message保存好信息
        message = update_message('', train_or_val,epoch, avg_loss_dict, index_dict)
        print(message)

        with open(self.log_name, "a") as log_file:
            log_file.write('%s\n' % message)

        #将这些信息参数打包成一个dict再返回去
        combined_dict = {'epoch': epoch}
        combined_dict.update(avg_loss_dict)
        combined_dict.update(index_dict)

        return combined_dict


    def train_val_plot_and_save_as_xlsx(self, train_index_list, val_index_list):
        """
        保存 train_index_list 和 val_index_list 中的字典数据到一个 Excel 文件中，
        并在键名上分别添加前缀 train_ 和 val_，根据 epoch 合并到一个表中，
        同时为每个指标绘制 train 和 val 的变化图。

        Args:
            train_index_list (list[dict]): 训练数据的字典列表。
            val_index_list (list[dict]): 验证数据的字典列表。
        """
        # 检查输入数据是否为空
        if not train_index_list:
            print("警告：train_index_list 为空！")
        if not val_index_list:
            print("警告：val_index_list 为空！")

        # 添加前缀到键名
        train_modified = [
            {f"train_{k}" if k != "epoch" else k: v for k, v in d.items()}
            for d in train_index_list
        ]
        val_modified = [
            {f"val_{k}" if k != "epoch" else k: v for k, v in d.items()}
            for d in val_index_list
        ]

        # 转换为 DataFrame
        train_df = pd.DataFrame(train_modified)
        val_df = pd.DataFrame(val_modified)

        # 根据 epoch 合并 train 和 val 数据
        merged_df = pd.merge(train_df, val_df, on="epoch", how="outer")

        # 打印合并后的 DataFrame
        print("\nMerged DataFrame:")
        print(merged_df)

        # 保存到 Excel 文件
        file_name = self.train_val_xlsx_name
        with pd.ExcelWriter(file_name) as writer:
            merged_df.to_excel(writer, sheet_name="Train_Val_Merged", index=False)

        print(f"数据已保存到 {file_name}")

        # 创建保存图表的文件夹
        plot_folder = self.train_val_index_plot
        os.makedirs(plot_folder, exist_ok=True)

        # 绘制每个指标的图表
        for column in merged_df.columns:
            if column.startswith("train_") and column != "epoch":
                metric_name = column[6:]  # 去掉 "train_" 前缀
                val_column = f"val_{metric_name}"

                if val_column in merged_df.columns:
                    plt.figure(figsize=(10, 6))
                    plt.plot(
                        merged_df["epoch"],
                        merged_df[column],
                        label="Train",
                        color="blue",
                        marker="o"
                    )
                    plt.plot(
                        merged_df["epoch"],
                        merged_df[val_column],
                        label="Validation",
                        color="orange",
                        marker="x"
                    )
                    plt.title(f"{metric_name} over Epochs")
                    plt.xlabel("Epoch")
                    plt.ylabel(metric_name)
                    plt.legend()
                    plt.grid(True)

                    # 保存图表
                    plot_path = os.path.join(plot_folder, f"{metric_name}.png")
                    plt.savefig(plot_path)
                    plt.close()
                    print(f"{metric_name} 图表已保存到 {plot_path}")

    def test_save_as_xlsx(self, mode,test_ID_list,test_loss_list,test_prob_batch_list,
                                          test_pred_batch_list,test_label_batch_list,checkpoint_name):
        # 创建 Excel 工作簿
        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "Test Results"

        # 写入标题
        headers = ["ID", "Probability", "Prediction", "True Label"]
        if test_loss_list and isinstance(test_loss_list[0], dict):  # 获取OrderedDict中的键
            headers.extend(list(test_loss_list[0].keys()))
        sheet.append(headers)

        # 写入数据
        for i in range(len(test_ID_list)):
            row = [
                test_ID_list[i],  # ID
                test_prob_batch_list[i],  # Probability
                test_pred_batch_list[i],  # Prediction
                test_label_batch_list[i],  # True Label
            ]
            # 添加 OrderedDict 中的各种 loss
            row.extend(test_loss_list[i].values())
            sheet.append(row)
        output_file = os.path.join(self.test_save_slxs_root,mode+"_test.xlsx")
        # 保存文件
        workbook.save(output_file)
        print(f"Results saved to {output_file}")

        index_dict = calculate_metrics(test_prob_batch_list, test_pred_batch_list, test_label_batch_list)
        print("————————现在进行 ",mode," 的测试——————————")
        for key, value in index_dict.items():
            print(f"{key}: {value}")

        # 记录在excel表上
        metric_save_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'test-150.xlsx')
        metric_headers = ["Checkpoint", "Mode", "Accuracy", "AUC", "Sensitivity", "Specificity",
                          "Precision", "F1", "False Negatives", "False Positives", "True Positives", "True Negatives"]

        # 检查文件是否存在，若不存在则新建文件并写入表头
        if not os.path.exists(metric_save_path):
            metric_wb = openpyxl.Workbook()
            metric_ws = metric_wb.active
            metric_ws.title = "Metrics"
            metric_ws.append(metric_headers)
        else:
            metric_wb = openpyxl.load_workbook(metric_save_path)
            metric_ws = metric_wb.active

        # 写入数据行
        metric_row = [checkpoint_name, mode]
        for key in metric_headers[2:]:  # 从 Accuracy 开始
            metric_row.append(index_dict.get(key, None))  # 若 key 不在字典中则写 None

        metric_ws.append(metric_row)
        metric_wb.save(metric_save_path)
        print(f"Metrics saved to {metric_save_path}")




