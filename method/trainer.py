import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from scipy.ndimage import gaussian_filter
from torch import nn

from loss import FocalLoss, BinaryDiceLoss
from tools import visualization, calculate_metric, calculate_average_metric
from .pgclip import PGCLIP
from .custom_clip import create_model_and_transforms
from . import grounding_dino_refinement
from .dataset_anomaly_detail_gpt import DatasetGPT


class PGCLIPTrainer(nn.Module):
    def __init__(
            self,
            # clip-related
            backbone, feat_list, input_dim, output_dim,

            # learning-related
            learning_rate, learning_rate_textpromptlearner, device, image_size,

            # model settings
            prompting_depth=3, prompting_length=2,
            prompting_branch='VL', prompting_type='SD',
            use_hsf=True, k_clusters=20,

            # new_settings

    ):

        super(PGCLIPTrainer, self).__init__()

        self.device = device
        self.feat_list = feat_list
        self.image_size = image_size
        self.prompting_branch = prompting_branch
        self.prompting_type = prompting_type

        self.loss_focal = FocalLoss()
        self.loss_dice = BinaryDiceLoss()

        ########### different model choices
        freeze_clip, _, self.preprocess = create_model_and_transforms(backbone, image_size,
                                                                      pretrained='openai')
        freeze_clip  = freeze_clip.to(device)
        freeze_clip.eval()

        self.clip_model = PGCLIP(freeze_clip=freeze_clip,
                                  text_channel=output_dim,
                                  visual_channel=input_dim,
                                  prompting_length=prompting_length,
                                  prompting_depth=prompting_depth,
                                  prompting_branch=prompting_branch,
                                  prompting_type=prompting_type,
                                  use_hsf=use_hsf,
                                  k_clusters=k_clusters,
                                  output_layers=feat_list,
                                  device=device,
                                  image_size=image_size).to(device)

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor()
        ])

        self.preprocess.transforms[0] = transforms.Resize(size=(image_size, image_size),
                                                          interpolation=transforms.InterpolationMode.BICUBIC,
                                                          max_size=None)

        self.preprocess.transforms[1] = transforms.CenterCrop(size=(image_size, image_size))

        # update parameters
        self.learnable_paramter_list = [
            'text_prompter',
            'visual_prompter',
            'patch_token_layer',
            'cls_token_layer',
            'dynamic_visual_prompt_generator',
            'dynamic_text_prompt_generator',
            # add new
            'covLayer',
            'textpromptlearner'
        ]

        self.params_to_update = []
        self.params_to_update_textpromptlearner = []
        for name, param in self.clip_model.named_parameters():
            # print(name)
            for update_name in self.learnable_paramter_list:
                if update_name in name:
                    if update_name == 'textpromptlearner':
                        self.params_to_update_textpromptlearner.append(param)
                    else:
                        # print(f'updated parameters--{name}: {update_name}')
                        self.params_to_update.append(param)

        # build the optimizer
        self.optimizer = torch.optim.AdamW([
            {'params': self.params_to_update, 'lr': learning_rate},
            {'params': self.params_to_update_textpromptlearner, 'lr': learning_rate_textpromptlearner},
        ], betas=(0.5, 0.999))

        # build gpt
        self.datasetgpt_used2eval = DatasetGPT()

    def save(self, path):
        self.save_dict = {}
        for param, value in self.state_dict().items():
            for update_name in self.learnable_paramter_list:
                if update_name in param:
                    # print(f'{param}: {update_name}')
                    self.save_dict[param] = value
                    break

        torch.save(self.save_dict, path)

    def load(self, path):
        self.load_state_dict(torch.load(path, map_location=self.device), strict=False)

    def train_one_batch(self, items):
        image = items['img'].to(self.device)
        cls_name = items['cls_name']

        # pixel level
        anomaly_map, anomaly_score, text_features_abnormal_origin,bias = self.clip_model(image, cls_name, aggregation=False)

        if not isinstance(anomaly_map, list):
            anomaly_map = [anomaly_map]

        # losses
        gt = items['img_mask'].to(self.device)
        gt = gt.squeeze()

        gt[gt > 0.5] = 1
        gt[gt <= 0.5] = 0

        is_anomaly = items['anomaly'].to(self.device)
        is_anomaly[is_anomaly > 0.5] = 1
        is_anomaly[is_anomaly <= 0.5] = 0

        # classification loss
        classification_loss = self.loss_focal(anomaly_score, is_anomaly.unsqueeze(1))

        # seg loss
        seg_loss = 0
        for am, in zip(anomaly_map):
            seg_loss += (self.loss_focal(am, gt) + self.loss_dice(am[:, 1, :, :], gt) +
                         self.loss_dice(am[:, 0, :, :], 1-gt))

        loss_ab = 0
        for k in range(len(text_features_abnormal_origin) - 1):
            for m in range(k + 1, len(text_features_abnormal_origin)):
                loss_ab = loss_ab + abs(torch.dot(text_features_abnormal_origin[k], text_features_abnormal_origin[m]) / (
                        torch.norm(text_features_abnormal_origin[k]) * torch.norm(text_features_abnormal_origin[m])))
                        
        loss_bias = torch.tensor(0.0, device=self.device)
        bias_gt0 = torch.zeros(768, device=self.device, dtype=bias.dtype)
        loss_mse = torch.nn.MSELoss()
        if is_anomaly.item() == 0:
            loss_bias = loss_mse(bias.squeeze(0), bias_gt0)
        

        loss = classification_loss + seg_loss + loss_ab * 0.1 + loss_bias

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss, classification_loss, seg_loss, loss_ab * 0.1,loss_bias

    def train_epoch(self, loader):
        self.clip_model.train()
        loss_list = []
        classification_loss_list = []
        seg_loss_list = []
        loss_ab_list = []
        loss_bias_list=[]

        for items in loader:
            loss, classification_loss, seg_loss, loss_ab,loss_bias = self.train_one_batch(items)

            loss_list.append(loss.item())
            classification_loss_list.append(classification_loss.item())
            seg_loss_list.append(seg_loss.item())
            loss_ab_list.append(loss_ab.item())
            loss_bias_list.append(loss_bias.item())

        return np.mean(loss_list), np.mean(classification_loss_list), np.mean(seg_loss_list), np.mean(loss_ab_list),np.mean(loss_bias_list)


    load_dino = grounding_dino_refinement.load_dino
    load_image = grounding_dino_refinement.load_image
    get_grounding_output = grounding_dino_refinement.get_grounding_output
    check_elements_in_array = grounding_dino_refinement.check_elements_in_array

    @torch.no_grad()
    def evaluation(self, dataloader, obj_list, save_fig, save_fig_dir=None, ifdino=False, groundingdino_config=None, grounded_checkpoint=None):
        self.clip_model.eval()

        if ifdino == True:
            (
                groundingdino_model, anomaly_status_general, dino_location, dataset_name
            ) = grounding_dino_refinement.prepare_grounding_dino(
                self, dataloader, groundingdino_config, grounded_checkpoint
            )

        results = {}
        results['cls_names'] = []
        results['imgs_gts'] = []
        results['anomaly_scores'] = []
        results['imgs_masks'] = []
        results['anomaly_maps'] = []
        results['imgs'] = []
        results['names'] = []

        with torch.no_grad(), torch.cuda.amp.autocast():
            image_indx = 0
            for indx, items in enumerate(dataloader):

                if ifdino == True:
                    boxes_filt, position = grounding_dino_refinement.localize_grounding_dino(
                        self, items, groundingdino_model, anomaly_status_general, dino_location, dataset_name
                    )

                if save_fig:
                    path = items['img_path']
                    for _path in path:
                        vis_image = cv2.resize(cv2.imread(_path), (self.image_size, self.image_size))
                        results['imgs'].append(vis_image)
                    cls_name = items['cls_name']
                    for _cls_name in cls_name:
                        image_indx += 1
                        results['names'].append('{:}-{:03d}'.format(_cls_name, image_indx))

                image = items['img'].to(self.device)
                cls_name = items['cls_name']
                results['cls_names'].extend(cls_name)
                gt_mask = items['img_mask']
                gt_mask[gt_mask > 0.5], gt_mask[gt_mask <= 0.5] = 1, 0

                for _gt_mask in gt_mask:
                    results['imgs_masks'].append(_gt_mask.squeeze(0).numpy())  # px

                # pixel level
                if ifdino == True:
                    anomaly_map, anomaly_score = self.clip_model(image, cls_name, aggregation=True, positions=position)

                    anomaly_map = grounding_dino_refinement.suppress_background(anomaly_map, boxes_filt)

                else:
                    anomaly_map, anomaly_score = self.clip_model(image, cls_name, aggregation=True)

                anomaly_map = anomaly_map.cpu().numpy()
                anomaly_score = anomaly_score.cpu().numpy()

                for _anomaly_map, _anomaly_score in zip(anomaly_map, anomaly_score):
                    _anomaly_map = gaussian_filter(_anomaly_map, sigma=4)
                    results['anomaly_maps'].append(_anomaly_map)
                    results['anomaly_scores'].append(_anomaly_score)

                is_anomaly = np.array(items['anomaly'])
                for _is_anomaly in is_anomaly:
                    results['imgs_gts'].append(_is_anomaly)

        # visualization
        if save_fig:
            print('saving fig.....')
            visualization.plot_sample_cv2(
                results['names'],
                results['imgs'],
                {'AdaCLIP': results['anomaly_maps']},
                results['imgs_masks'],
                save_fig_dir
            )

        metric_dict = dict()
        for obj in obj_list:
            metric_dict[obj] = dict()

        for obj in obj_list:
            metric = calculate_metric(results, obj)
            obj_full_name = f'{obj}'
            metric_dict[obj_full_name] = metric

        metric_dict['Average'] = calculate_average_metric(metric_dict)

        return metric_dict
