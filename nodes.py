import folder_paths
from PIL import Image
import numpy as np
from ultralytics import YOLO
import torch
import torch.nn.functional as F
import os
import requests
from tqdm import tqdm

from comfy_extras.nodes_images import ImageCrop

items = ['face','person','bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',  'dog', 'horse',  'sheep','cow', 'elephant', 'bear',  'zebra', 'giraffe',  'backpack',  'umbrella', 'handbag', 'tie', 'suitcase',  'frisbee',  'skis',  'snowboard',  'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',  'surfboard', 'tennis racket','bottle', 'wine glass', 'cup', 'fork',  'knife',  'spoon',  'bowl', 'banana', 'apple', 'sandwich',  'orange',  'broccoli', 'carrot',  'hot dog',  'pizza',  'donut',  'cake', 'chair',  'couch', 'potted plant',  'bed', 'dining table', 'toilet',  'tv',  'laptop',  'mouse', 'remote', 'keyboard',  'cell phone',  'microwave',  'oven',  'toaster', 'sink',  'refrigerator', 'book',  'clock',  'vase',  'scissors',  'teddy bear',  'hair drier', 'toothbrush']

folder_paths.folder_names_and_paths["yolov8"] = ([os.path.join(folder_paths.models_dir, "yolov8")], folder_paths.supported_pt_extensions)

class ToolYoloDetectionNode:
    
    def __init__(self):
        pass
    
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "object": (items, ),
                "padding": ("INT", {"default": 0, "min": 0, "max": 10000, "step": 1}),
            },
        }

    RETURN_TYPES = ("BBOX","IMAGE","IMAGE","IMAGE","MASK","MASK",)
    RETURN_NAMES = ("bounding box", "image yolo detections","image original crop","image square crop","mask original crop","mask square crop")
    FUNCTION = "detect"
    CATEGORY = "ToolYoloCropper"

    def download_large_file(self,url, filename):
        exists = os.path.exists(filename)
        if exists:
            pass
        else:
            print("downloading "+url + " to "+filename)
            directory = os.path.dirname(filename)
            if not os.path.exists(directory):
                os.makedirs(directory)
            with requests.get(url, stream=True) as r:
                r.raise_for_status()
                total_size_in_bytes = int(r.headers.get('content-length', 0))
                block_size = 1024  # 1 Kibibyte
                progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True)
                with open(filename, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        progress_bar.update(len(chunk)) 
                        f.write(chunk)

    def tensor2rgba(self,t: torch.Tensor) -> torch.Tensor:
        size = t.size()
        if (len(size) < 4):
            return t.unsqueeze(3).repeat(1, 1, 1, 4)
        elif size[3] == 1:
            return t.repeat(1, 1, 1, 4)
        elif size[3] == 3:
            alpha_tensor = torch.ones((size[0], size[1], size[2], 1))
            return torch.cat((t, alpha_tensor), dim=3)
        else:
            return t

    def filterbiggestbox(self,_boxes):
        currentselectedindex = -1
        currentarea = -1

        for idx, box in enumerate(_boxes):
            area = box[2]*box[3]
            if area > currentarea:
                currentarea = area
                currentselectedindex = idx

        return currentselectedindex
    
    def getIndexForItem(self, _chosenitem):
         for idx, item in enumerate(items):
            if _chosenitem == item:
                return idx 
    
    def getBoxesXYWHForSelectedItem(self, _itemindex,_boxes_cls,_all_boxes):
        _xyhw_boxes_for_selected_item = []
        for idx, index in enumerate(_boxes_cls):
            if index == _itemindex:
                _xyhw_boxes_for_selected_item.append(_all_boxes.xywh[idx])
        return _xyhw_boxes_for_selected_item

    def crop_with_padding(self, image_tensor, target_width, target_height, start_x, start_y):
        """
        裁剪图像并确保输出为指定尺寸，如果超出边界则添加黑色填充
        """
        batch_size, img_height, img_width, channels = image_tensor.shape
        
        # 创建目标尺寸的黑色图像
        result = torch.zeros((batch_size, target_height, target_width, channels), dtype=image_tensor.dtype)
        
        # 计算实际可以从原图中裁剪的区域
        src_x1 = max(0, start_x)
        src_y1 = max(0, start_y)
        src_x2 = min(img_width, start_x + target_width)
        src_y2 = min(img_height, start_y + target_height)
        
        # 计算在目标图像中的位置
        dst_x1 = max(0, -start_x)
        dst_y1 = max(0, -start_y)
        dst_x2 = dst_x1 + (src_x2 - src_x1)
        dst_y2 = dst_y1 + (src_y2 - src_y1)
        
        # 复制有效区域到结果图像
        if src_x2 > src_x1 and src_y2 > src_y1:
            result[:, dst_y1:dst_y2, dst_x1:dst_x2, :] = image_tensor[:, src_y1:src_y2, src_x1:src_x2, :]
        
        return result

    def detect(self, image, object, padding):
        self.download_large_file('https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8l.pt',os.path.join(folder_paths.get_folder_paths("yolov8")[0],'yolov8l.pt'))
        self.download_large_file('https://huggingface.co/spaces/cc1234/stashface/resolve/main/.deepface/weights/yolov8n-face.pt?download=true',os.path.join(folder_paths.get_folder_paths("yolov8")[0],'yolov8n-face.pt'))

        # Convert tensor to numpy array and then to PIL Image
        image_tensor = image
        image_np = image_tensor.cpu().numpy()
        image = Image.fromarray((image_np.squeeze(0) * 255).astype(np.uint8))

        if object == "face":
            model = YOLO(f'{os.path.join(folder_paths.models_dir, "yolov8")}/yolov8n-face.pt')
        else:
            model = YOLO(f'{os.path.join(folder_paths.models_dir, "yolov8")}/yolov8l.pt')
      
        results = model(image)

        im_array = results[0].plot()
        im = Image.fromarray(im_array[...,::-1])
        image_tensor_out = torch.tensor(np.array(im).astype(np.float32) / 255.0) 
        image_tensor_out = torch.unsqueeze(image_tensor_out, 0)

        if results[0].boxes.shape[0] != 0:
            bbox = None

            if object == "face": 
                biggestbox_index = self.filterbiggestbox(results[0].boxes.xywh)
                bbox=results[0].boxes.xywh[biggestbox_index]
            else:
                selectedobjectindex = self.getIndexForItem(object)
                selectedboxes = self.getBoxesXYWHForSelectedItem(selectedobjectindex-1,results[0].boxes.cls,results[0].boxes)
                if len(selectedboxes) != 0:
                    biggestbox_index = self.filterbiggestbox(selectedboxes)
                else:
                    return ([0,0,0,],image_tensor,image_tensor,image_tensor,image_tensor,image_tensor)
                
                bbox=selectedboxes[biggestbox_index]

            center_x = bbox[0]
            center_y = bbox[1]
            w = bbox[2]+padding
            h = bbox[3]+padding
            x = center_x - (w/2.0)
            y = center_y - (h/2.0)

            origw = bbox[2]
            origh = bbox[3]
            origx = center_x - (origw/2.0)
            origy = center_y - (origh/2.0)
            
            # 原始裁剪
            _original_cropper = ImageCrop()
            _original_cropper_d = _original_cropper.crop(image_tensor,int(origw.item()),int(origh.item()),int(origx.item()),int(origy.item()))
            
            # 创建原始mask
            imagewidth = image_tensor.shape[2]
            imageheight= image_tensor.shape[1]

            mask_orginal = torch.zeros((imageheight, imagewidth))
            mask_orginal[int(origy.item()):int(origy.item()+origh.item())+1, int(origx.item()):int(origx.item()+origw.item())+1] = 1

            # 计算正方形裁剪参数
            square_size = max(w, h)  # 取较大的边作为正方形边长
            
            # 计算正方形的中心对齐坐标
            square_x = center_x - (square_size/2.0)
            square_y = center_y - (square_size/2.0)
            
            # 使用新的裁剪函数，确保输出是正方形
            cropped_square = self.crop_with_padding(
                image_tensor, 
                int(square_size.item()), 
                int(square_size.item()), 
                int(square_x.item()), 
                int(square_y.item())
            )
            
            # 创建正方形mask（注意：mask也需要适应可能超出边界的情况）
            mask_square = torch.zeros((imageheight, imagewidth))
            
            # 计算mask的有效区域
            mask_x1 = max(0, int(square_x.item()))
            mask_y1 = max(0, int(square_y.item()))
            mask_x2 = min(imagewidth, int(square_x.item() + square_size.item()))
            mask_y2 = min(imageheight, int(square_y.item() + square_size.item()))
            
            if mask_x2 > mask_x1 and mask_y2 > mask_y1:
                mask_square[mask_y1:mask_y2, mask_x1:mask_x2] = 1
        
            return (
                [int(square_x.item()), int(square_y.item()), int(square_size.item()), int(square_size.item())],
                image_tensor_out,
                _original_cropper_d[0],
                cropped_square,
                mask_orginal,
                mask_square
            )
        else:
            return ([0,0,0,],image_tensor,image_tensor,image_tensor,image_tensor,image_tensor)


NODE_CLASS_MAPPINGS = {
    "ToolYoloCropper": ToolYoloDetectionNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ToolYoloCropper": "ToolYoloCropper"
}