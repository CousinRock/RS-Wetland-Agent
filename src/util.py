import os
import io
import json
import torch
import torch.nn as nn
import base64
import rasterio
import numpy as np
from PIL import Image
import datetime

def _robust_normalize(rgb):
    """2%-98% 分位数拉伸 + 自动 Gamma 校正（正确处理NaN值）"""
    rgb = rgb.astype(np.float32)
    out = np.zeros_like(rgb)

    # --- Step 1: 每个通道做分位数拉伸（只基于有效像素）---
    for i in range(3):
        channel = rgb[:, :, i]
        
        # 只对有效像素（非NaN）计算分位数
        valid_pixels = channel[np.isfinite(channel)]
        
        if len(valid_pixels) == 0:
            # 如果所有像素都是NaN，保持原样
            out[:, :, i] = channel
            continue
        
        # 计算有效像素的分位数
        low, high = np.percentile(valid_pixels, (2, 98))

        # 防止 high == low 导致除 0
        if high - low < 1e-6:
            # 如果范围太小，使用最小最大值
            if valid_pixels.max() - valid_pixels.min() > 1e-6:
                low, high = valid_pixels.min(), valid_pixels.max()
            else:
                out[:, :, i] = channel
                continue
        else:
            # 归一化有效像素，NaN保持为NaN
            out[:, :, i] = np.where(
                np.isfinite(channel),
                np.clip((channel - low) / (high - low), 0, 1),
                channel  # NaN保持为NaN
            )

    # --- Step 2: 自动 Gamma 校正（只基于有效像素）---
    valid_mask = np.isfinite(out)
    if np.any(valid_mask):
        mean_val = out[valid_mask].mean()
        if mean_val < 0.4:
            gamma = 0.7       # 图像偏黑 → 拉亮
        elif mean_val > 0.6:
            gamma = 1.3       # 图像偏亮 → 压暗
        else:
            gamma = 1.0       # 正常 → 不处理
        
        # 只对有效像素应用gamma校正
        out = np.where(valid_mask, np.power(out, gamma), out)
    else:
        # 如果所有像素都是NaN，保持原样
        pass

    return np.clip(out, 0, 1)

def generate_result_preview(image_path: str) -> str:
    """为 TIF 影像生成亮度自适应的 PNG base64 预览"""
    try:
        if not os.path.exists(image_path):
            print(f"图像路径不存在: {image_path}")
            return None
            
        with rasterio.open(image_path) as src:
            data = src.read()

            # --- 自动选择 3 个通道 ---
            if data.shape[0] >= 3:
                rgb_data = data[:3, :, :].transpose(1, 2, 0)
            elif data.shape[0] == 1:
                rgb_data = np.repeat(data.transpose(1, 2, 0), 3, axis=2)
            else:
                rgb_data = data[-3:, :, :].transpose(1, 2, 0)

            # --- 自适应亮度校正（正确处理NaN值）---
            rgb_data = _robust_normalize(rgb_data)
            
            # 归一化后，将NaN替换为0（黑色），以便正确显示
            rgb_data = np.where(np.isfinite(rgb_data), rgb_data, 0)

            # 转为 uint8
            rgb_uint8 = (rgb_data * 255).astype(np.uint8)
            pil_img = Image.fromarray(rgb_uint8)

            # 写入 buffer
            buffer = io.BytesIO()
            pil_img.save(buffer, format='PNG')
            buffer.seek(0)

            # base64 编码
            return base64.b64encode(buffer.getvalue()).decode()

    except Exception as e:
        print(f"生成结果预览失败: {e}")
        return None

class ModelRegistry:
    def __init__(self, registry_file=None):
        if registry_file is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            print('base_dir:',base_dir)
            registry_file = os.path.join(base_dir, "config", "models.json")

        if not os.path.exists(registry_file):
            raise FileNotFoundError(f"模型描述文件 {registry_file} 不存在！")

        with open(registry_file, "r", encoding="utf-8") as f:
            self.registry = json.load(f)

    def get_model_info(self):
        return self.registry
    
class ConvLSTMCell(nn.Module):
    '''
    github:https://github.com/ndrplz/ConvLSTM_pytorch/tree/master
    '''

    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        """
        Initialize ConvLSTM cell.

        Parameters
        ----------
        input_dim: int
            Number of channels of input tensor.
        hidden_dim: int
            Number of channels of hidden state.
        kernel_size: (int, int)
            Size of the convolutional kernel.
        bias: bool
            Whether or not to add the bias.
        """

        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.kernel_size = kernel_size
        self.padding = kernel_size[0] // 2, kernel_size[1] // 2
        self.bias = bias

        self.conv = nn.Conv2d(in_channels=self.input_dim + self.hidden_dim,
                              out_channels=4 * self.hidden_dim,
                              kernel_size=self.kernel_size,
                              padding=self.padding,
                              bias=self.bias)

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state

        combined = torch.cat([input_tensor, h_cur], dim=1)  # concatenate along channel axis

        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, c_next

    def init_hidden(self, batch_size, image_size):
        height, width = image_size
        return (torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device),
                torch.zeros(batch_size, self.hidden_dim, height, width, device=self.conv.weight.device))


class ConvLSTM(nn.Module):

    """
    github:https://github.com/ndrplz/ConvLSTM_pytorch/tree/master

    Parameters:
        input_dim: Number of channels in input
        hidden_dim: Number of hidden channels
        kernel_size: Size of kernel in convolutions
        num_layers: Number of LSTM layers stacked on each other
        batch_first: Whether or not dimension 0 is the batch or not
        bias: Bias or no bias in Convolution
        return_all_layers: Return the list of computations for all layers
        Note: Will do same padding.

    Input:
        A tensor of size B, T, C, H, W or T, B, C, H, W
    Output:
        A tuple of two lists of length num_layers (or length 1 if return_all_layers is False).
            0 - layer_output_list is the list of lists of length T of each output
            1 - last_state_list is the list of last states
                    each element of the list is a tuple (h, c) for hidden state and memory
    Example:
        >> x = torch.rand((32, 10, 64, 128, 128))
        >> convlstm = ConvLSTM(64, 16, 3, 1, True, True, False)
        >> _, last_states = convlstm(x)
        >> h = last_states[0][0]  # 0 for layer index, 0 for h index
    """

    def __init__(self, input_dim, hidden_dim, kernel_size, num_layers,
                 batch_first=False, bias=True, return_all_layers=False):
        super(ConvLSTM, self).__init__()

        self._check_kernel_size_consistency(kernel_size)

        # Make sure that both `kernel_size` and `hidden_dim` are lists having len == num_layers
        kernel_size = self._extend_for_multilayer(kernel_size, num_layers)
        hidden_dim = self._extend_for_multilayer(hidden_dim, num_layers)
        if not len(kernel_size) == len(hidden_dim) == num_layers:
            raise ValueError('Inconsistent list length.')

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.bias = bias
        self.return_all_layers = return_all_layers

        cell_list = []
        for i in range(0, self.num_layers):
            cur_input_dim = self.input_dim if i == 0 else self.hidden_dim[i - 1]

            cell_list.append(ConvLSTMCell(input_dim=cur_input_dim,
                                          hidden_dim=self.hidden_dim[i],
                                          kernel_size=self.kernel_size[i],
                                          bias=self.bias))

        self.cell_list = nn.ModuleList(cell_list)

    def forward(self, input_tensor, hidden_state=None):
        """

        Parameters
        ----------
        input_tensor: todo
            5-D Tensor either of shape (t, b, c, h, w) or (b, t, c, h, w)
        hidden_state: todo
            None. todo implement stateful

        Returns
        -------
        last_state_list, layer_output
        """
        if not self.batch_first:
            # (t, b, c, h, w) -> (b, t, c, h, w)
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4)

        b, _, _, h, w = input_tensor.size()

        # Implement stateful ConvLSTM
        if hidden_state is not None:
            raise NotImplementedError()
        else:
            # Since the init is done in forward. Can send image size here
            hidden_state = self._init_hidden(batch_size=b,
                                             image_size=(h, w))

        layer_output_list = []
        last_state_list = []

        seq_len = input_tensor.size(1)
        cur_layer_input = input_tensor

        for layer_idx in range(self.num_layers):

            h, c = hidden_state[layer_idx]
            output_inner = []
            for t in range(seq_len):
                h, c = self.cell_list[layer_idx](input_tensor=cur_layer_input[:, t, :, :, :],
                                                 cur_state=[h, c])
                output_inner.append(h)

            layer_output = torch.stack(output_inner, dim=1)
            cur_layer_input = layer_output

            layer_output_list.append(layer_output)
            last_state_list.append([h, c])

        if not self.return_all_layers:
            layer_output_list = layer_output_list[-1:]
            last_state_list = last_state_list[-1:]

        return layer_output_list, last_state_list

    def _init_hidden(self, batch_size, image_size):
        init_states = []
        for i in range(self.num_layers):
            init_states.append(self.cell_list[i].init_hidden(batch_size, image_size))
        return init_states

    @staticmethod
    def _check_kernel_size_consistency(kernel_size):
        if not (isinstance(kernel_size, tuple) or
                (isinstance(kernel_size, list) and all([isinstance(elem, tuple) for elem in kernel_size]))):
            raise ValueError('`kernel_size` must be tuple or list of tuples')

    @staticmethod
    def _extend_for_multilayer(param, num_layers):
        if not isinstance(param, list):
            param = [param] * num_layers
        return param