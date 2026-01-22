from crewai.tools import BaseTool
from pydantic import BaseModel, Field
from typing import Tuple
from omegaconf import OmegaConf
from rasterio.transform import Affine
import torch
import rasterio
import numpy as np
import os
import opensr_model


class SuperResolutionToolSchema(BaseModel):
    """Input schema for the Super Resolution tool."""

    input_lr_path: str = Field(description="Path to the low-resolution GeoTIFF image.")
    output_sr_path: str = Field(description="Path where the super-resolved GeoTIFF will be saved.")
    output_uncertainty_path: str = Field(
        default=None,
        description="path to save the uncertainty map GeoTIFF."
    )
    sampling_steps: int = Field(
        default=100,
        ge=1,
        description="Number of diffusion sampling steps."
    )
    n_variations: int = Field(
        default=25,
        ge=1,
        description="Number of Monte-Carlo samples for uncertainty estimation."
    )
    rgb_nir_bands: list[int] = Field(
        default=[3, 2, 1, 4],
        description="List of 1-based band indices to read from the input image (e.g., [3,2,1,4] for RGB+NIR)."
    )   

class SuperResolutionTool(BaseTool):
    """Super-resolution tool based on OpenSR latent diffusion model."""

    name: str = "Super Resolution Tool"
    description: str = """Enhance spatial resolution of remote sensing imagery using OpenSR latent diffusion.
    
    Capabilities:
    1. Load a low-resolution GeoTIFF and upscale it using a pretrained diffusion model.
    2. Optionally generate an uncertainty map via Monte-Carlo sampling.
    3. Preserve geospatial metadata when saving the outputs.
    
    Typical usage:
    - Provide low-resolution Sentinel/Landsat imagery (at least 4 bands).
    - Specify output paths for the enhanced image (and optional uncertainty map).
    - Configure diffusion sampling steps and uncertainty iterations if needed.
    """
    args_schema: type[BaseModel] = SuperResolutionToolSchema

    def _load_model(self, config_path: str, device: str):
        """Load the OpenSR model using provided configuration."""
        if opensr_model is None:
            raise ImportError("opensr_model is not installed. Please install opensr-model package.")

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        config = OmegaConf.load(config_path)
        model = opensr_model.SRLatentDiffusion(config, device=device)
        model.load_pretrained(config.ckpt_version)
        model.eval()
        return model

    def _load_image_tensor(self, image_path: str, device: str, bands: list[int]
    ) -> Tuple[torch.Tensor, dict]:
        """
        Load only specified bands of a multispectral GeoTIFF as a PyTorch tensor.

        Args:
            image_path (str): Path to input GeoTIFF.
            device (str): Device to move the tensor to ('cpu' or 'cuda').
            bands (list[int]): List of 1-based band indices to read.

        Returns:
            Tuple[torch.Tensor, dict]: Tensor (1, C, H, W) and rasterio profile.

        Raises:
            FileNotFoundError: If input image does not exist.
            ValueError: If any band index is out of range.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Input image does not exist: {image_path}")

        with rasterio.open(image_path) as src:
            n_bands = src.count
            if min(bands) < 1 or max(bands) > n_bands:
                raise ValueError(
                    f"Input image has {n_bands} bands, requested bands {bands} out of range."
                )
            image = src.read(bands)  # shape: (4, H, W)
            profile = src.profile

        image = image.astype(np.float32)
        tensor = torch.from_numpy(image).unsqueeze(0).to(device)
        return tensor, profile

    def _save_geotiff(self, data: np.ndarray, reference_profile: dict, output_path: str, scale: int = 4):
        """
        Save a 2D or 3D NumPy array as a GeoTIFF with super-resolution scaling 
        and corrected georeference.

        Args:
            data (np.ndarray): Image array to save. Can be:
                - 2D array (H, W) for a single-band image
                - 3D array (C, H, W) for multi-band images (e.g., RGB+NIR)
            reference_profile (dict): Rasterio metadata from a reference GeoTIFF. 
                Used to preserve CRS, transform, and other metadata.
            output_path (str): Path to save the output GeoTIFF.
            scale (int, optional): Super-resolution scale factor. Default is 4.
                This adjusts the affine transform to ensure georeference matches 
                the original image.

        Returns:
            None
                Writes the image to disk at the specified output path.
        """
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        if data.ndim == 2:
            data = data[np.newaxis, ...]

        # Update profile and transform
        profile = reference_profile.copy()
        old_transform = profile['transform']
        new_transform = Affine(
            old_transform.a / scale, old_transform.b, old_transform.c,
            old_transform.d, old_transform.e / scale, old_transform.f
        )
        profile.update(
            dtype=rasterio.float32,
            count=data.shape[0],
            height=data.shape[1],
            width=data.shape[2],
            compress='lzw',
            transform=new_transform
        )

        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(data.astype(np.float32))

    def _run(
        self,
        input_lr_path: str,
        output_sr_path: str,
        output_uncertainty_path: str,
        sampling_steps: int = 100,
        n_variations: int = 25,
        rgb_nir_bands: list[int] = [3, 2, 1, 4],
    ) -> dict:
        """
        Perform super-resolution on RGB+NIR bands of a multispectral GeoTIFF using OpenSR latent diffusion.

        Args:
            input_lr_path (str): Path to the input low-resolution GeoTIFF.
            output_sr_path (str): Path to save the super-resolution GeoTIFF.
            output_uncertainty_path (str): Path to save the uncertainty map GeoTIFF.
            sampling_steps (int): Number of diffusion sampling steps. Default is 100.
            n_variations (int): Number of samples to compute uncertainty. Default is 25.
            rgb_nir_bands (list[int]): List of 4 band indices corresponding to [R, G, B, NIR].

        Returns:
            Tuple[np.ndarray, np.ndarray]: Tuple containing:
                - sr_image: Super-resolution image as a NumPy array (4, H, W)
                - uncertainty: Uncertainty map as a NumPy array (H, W)
        """
        if len(rgb_nir_bands) != 4:
            raise ValueError("rgb_nir_bands must be a list of 4 integers: [R, G, B, NIR]")
        try:
            computation_device = "cuda" if torch.cuda.is_available() else "cpu"
            config_path: str = "../config/config_10m.yaml"
            print(f"🧠 设备: {computation_device}")
            print(f"📥 输入影像: {input_lr_path}")
            print(f"📄 配置文件: {config_path}")

            lr_tensor, profile = self._load_image_tensor(
                input_lr_path, computation_device, bands=rgb_nir_bands
            )

            with torch.no_grad():
                model = self._load_model(config_path, computation_device)
                print(f"🚀 开始执行超分辨率，采样步数: {sampling_steps}")
                sr_tensor = model.forward(lr_tensor, sampling_steps=sampling_steps)

                if isinstance(sr_tensor, torch.Tensor):
                    sr_tensor = sr_tensor.detach().cpu().numpy()
                else:  # pragma: no cover
                    sr_tensor = np.array(sr_tensor)

                sr_image = sr_tensor.squeeze(0)
                self._save_geotiff(sr_image, profile, output_sr_path,4)
                print(f"✅ 超分辨率影像已保存: {output_sr_path}")

                result = {
                    "status": "success",
                    "super_resolved_path": output_sr_path,
                    "device": computation_device,
                    "sampling_steps": sampling_steps
                }

                # 无论 output_uncertainty_path 是否为 None，都生成和保存不确定性图（与主图同时输出）
                print(f"📊 计算不确定性地图，采样次数: {n_variations}")
                unc_tensor = model.uncertainty_map(
                    lr_tensor, n_variations=n_variations
                )
                if isinstance(unc_tensor, torch.Tensor):
                    unc_tensor = unc_tensor.detach().cpu().numpy()
                uncertainty = np.squeeze(unc_tensor).astype(np.float32)

                # 如果没有指定保存路径，则自动生成一个路径
                if not output_uncertainty_path or output_uncertainty_path == "":
                    import os
                    base, ext = os.path.splitext(output_sr_path)
                    output_uncertainty_path = f"{base}_uncertainty{ext}"

                self._save_geotiff(uncertainty, profile, output_uncertainty_path,4)
                print(f"✅ 不确定性地图已保存: {output_uncertainty_path}")
                result["uncertainty_map_path"] = output_uncertainty_path
                result["n_variations"] = n_variations

                return result

        except FileNotFoundError as e:
            error_msg = str(e)
        except ImportError as e:
            error_msg = f"依赖缺失: {str(e)}"
        except Exception as e:  # pragma: no cover
            import traceback
            error_msg = f"超分辨率处理失败: {str(e)}"
            traceback.print_exc()

        print(f"❌ {error_msg}")
        return {
            "status": "error",
            "error": error_msg
        }
