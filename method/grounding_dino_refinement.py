"""Grounding DINO localization and response suppression during evaluation."""

import copy
import re

import cv2
import torch
from PIL import Image

import method.GroundingDINO.groundingdino.datasets.transforms as T
from method.GroundingDINO.groundingdino.models import build_model
from method.GroundingDINO.groundingdino.util.slconfig import SLConfig
from method.GroundingDINO.groundingdino.util.utils import (
    clean_state_dict,
    get_phrases_from_posmap,
)


def load_dino(self, model_config_path, model_checkpoint_path, device):
    args = SLConfig.fromfile(model_config_path)
    args.device = device
    model = build_model(args)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu", weights_only=False)
    load_res = model.load_state_dict(clean_state_dict(checkpoint), strict=False)
    print(load_res)
    _ = model.eval()
    return model

def load_image(self,image_path):
    # load image
    try:
        image_pil = Image.open(image_path).convert("RGB")  # load image
    except:
        try:
            img_cv = cv2.imread(image_path)
            img_cv = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            image_pil = Image.fromarray(img_cv)
        except:
            raise ValueError(f"无法读取TIFF文件: {image_path}")
    transform = T.Compose(
        [
            T.RandomResize([self.image_size, self.image_size], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
    )
    image, _ = transform(image_pil, None)  # 3, h, w
    return image_pil, image

def get_grounding_output(
        self,
        model,
        image,
        caption,
        box_threshold,
        text_threshold,
        category,
        with_logits=True,
        area_thr=0.8,
):
    caption = caption.lower()
    caption = caption.strip()
    if not caption.endswith("."):
        caption = caption + "."
    model = model.to(self.device)
    image = image.to(self.device)
    with torch.no_grad():
        outputs = model(image[None], captions=[caption])
    logits = outputs["pred_logits"].cpu().sigmoid()[0]  # (nq, 256)
    boxes = outputs["pred_boxes"].cpu()[0]  # (nq, 4)

    # filter output
    logits_filt = logits.clone()
    boxes_filt = boxes.clone()
    boxes_area = boxes_filt[:, 2] * boxes_filt[:, 3]
    filt_mask = torch.bitwise_and(
        (logits_filt.max(dim=1)[0] > box_threshold), (boxes_area < area_thr)
    )

    if torch.sum(filt_mask) == 0:  # in case there are no matches
        filt_mask = torch.argmax(logits_filt.max(dim=1)[0])
        logits_filt = logits_filt[filt_mask].unsqueeze(0)  # num_filt, 256
        boxes_filt = boxes_filt[filt_mask].unsqueeze(0)
    else:
        logits_filt = logits_filt[filt_mask]  # num_filt, 256
        boxes_filt = boxes_filt[filt_mask]  # num_filt, 4

    # get phrase
    tokenlizer = model.tokenizer
    tokenized = tokenlizer(caption)

    # build pred
    pred_phrases = []
    boxes_filt_category = []
    for logit, box in zip(logits_filt, boxes_filt):
        pred_phrase = get_phrases_from_posmap(
            logit > text_threshold, tokenized, tokenlizer
        )
        if with_logits:
            pred_phrases.append(pred_phrase + f"({str(logit.max().item())[:4]})")
        else:
            pred_phrases.append(pred_phrase)
        boxes_filt_category.append(box)
    boxes_filt_category = torch.stack(boxes_filt_category, dim=0)

    return boxes_filt_category, pred_phrases

def check_elements_in_array(self,arr1, arr2):
    at = False
    for elem in arr1:
        if elem in arr2:
            at = True
            break
    return at


def prepare_grounding_dino(self, dataloader, groundingdino_config, grounded_checkpoint):
    # 加载GroundingDINO模型
    groundingdino_config = groundingdino_config
    grounded_checkpoint = grounded_checkpoint
    groundingdino_model = self.load_dino(groundingdino_config, grounded_checkpoint, device=self.device)
    anomaly_status_general = ["anomaly", "damage", "broken", "defect", "contamination"]

    dino_location = {"top left": [(0, 0), (172, 172)],
                     "top": [(173, 0), (344, 172)],
                     "top right": [(345, 0), (517, 172)],
                     "left": [(0, 173), (172, 344)],
                     "center": [(173, 173), (344, 344)],
                     "right": [(345, 173), (517, 344)],
                     "bottom left": [(0, 345), (172, 517)],
                     "bottom": [(173, 345), (344, 517)],
                     "bottom right": [(345, 345), (517, 517)]}

    dataset_name = dataloader.dataset.__class__.__name__
    return groundingdino_model, anomaly_status_general, dino_location, dataset_name


def localize_grounding_dino(self, items, groundingdino_model, anomaly_status_general, dino_location, dataset_name):
    # 提示，先写的dino加入
    cls_name_todino = items["cls_name"][0]
    choose_dataset_anomaly_detail_gpt = self.datasetgpt_used2eval.choose_dataset_anomaly_detail_gpt(dataset_name=dataset_name, cls_name_todino=cls_name_todino)
    text_prompt = " . ".join(anomaly_status_general + choose_dataset_anomaly_detail_gpt)

    # 加载并预处理图像
    image_path = items['img_path'][0]
    _, image_dino = self.load_image(image_path)

    # 运行dino
    boxes_filt, pred_phrases = self.get_grounding_output(
        groundingdino_model, image_dino, text_prompt, box_threshold=0.25, text_threshold=0.25,
        category=cls_name_todino, area_thr=0.7)

    # 删除不是异常的矩形框
    boxes_filt_copy = copy.deepcopy(boxes_filt)

    for i in range(boxes_filt.size(0)):
        if not self.check_elements_in_array(
                choose_dataset_anomaly_detail_gpt + anomaly_status_general,
                pred_phrases[i]):
            pred_phrases[i] += "#$%"
            # boxes_filt_copy = torch.cat([boxes_filt_copy[:i], boxes_filt_copy[i+1:]])
            continue
        boxes_filt_copy[i] = boxes_filt_copy[i] * torch.Tensor(
            [self.image_size, self.image_size, self.image_size, self.image_size])
        boxes_filt_copy[i][:2] -= boxes_filt_copy[i][2:] / 2
        boxes_filt_copy[i][2:] += boxes_filt_copy[i][:2]
    boxes_filt = boxes_filt_copy.cpu()

    position = []
    max_box = None
    max_pred = 0
    for i in range(boxes_filt.size(0)):
        if '#$%' in pred_phrases[i]:
            continue
        number = float(re.search(r'\((.*?)\)', pred_phrases[i]).group(1))
        if (number >= max_pred):
            max_box = boxes_filt[i]
            max_pred = number
    if max_box != None:
        center = (max_box[0] + max_box[2]) / 2, (max_box[1] + max_box[3]) / 2
    else:
        center = 259, 259
    for region, ((x1, y1), (x2, y2)) in dino_location.items():
        if x1 <= center[0] <= x2 and y1 <= center[1] <= y2:
            position.append(region)
            break
    return boxes_filt, position


def suppress_background(anomaly_map, boxes_filt):
    # dino choose
    anomaly_map_copy = anomaly_map.clone()
    for rect in boxes_filt:
        left_top_x = int(rect[0].item())
        left_top_y = int(rect[1].item())
        right_bottom_x = int(rect[2].item())
        right_bottom_y = int(rect[3].item())
        anomaly_map_copy[:, left_top_y:right_bottom_y, left_top_x:right_bottom_x] = 1
    anomaly_map = torch.where(anomaly_map_copy == 1, anomaly_map, anomaly_map * 0.7)
    return anomaly_map
