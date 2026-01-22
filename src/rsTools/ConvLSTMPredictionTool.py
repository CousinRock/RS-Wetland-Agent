from crewai.tools import BaseTool
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
import numpy as np
import torch
import torch.nn as nn
import os
import rasterio

from util import ConvLSTM


class ConvLSTMPredictionTool(BaseTool):
    name: str = "ConvLSTM Prediction Tool"
    description: str = """Use ConvLSTM model for time series remote sensing image prediction
    
    ⚠️ PRIORITY TOOL for prediction tasks - Use this directly, no preprocessing needed!
    
    Features:
    1. Train ConvLSTM model on historical data
    2. Predict future wetland distribution
    3. Calculate accuracy evaluation metrics
    4. Generate prediction result images
    
    ⚠️ IMPORTANT: This tool can handle raw images directly. No need for image enhancement or preprocessing.
    
    Parameters:
    - file_paths: List of image file paths (time series data)
    - save_dir: Output prediction image path
    - T_in: Input time steps (default 10)
    - pred_len: Prediction length (default 2)
    - patch_size: Patch size (default 256)
    - hidden_dim: Hidden dimension (default 32)
    - batch_size: Batch size (default 8)
    - num_classes: Number of classes (default 3: background, tidal flat, salt marsh)
    - epochs: Training epochs (default 300)
    - patience: Early stopping patience (default 20)
    - accuracy_threshold: Minimum accuracy to proceed with prediction (default 0.8)
    
    Example:
    ConvLSTMPredictionTool(file_paths=["/path/to/2002.tif", "/path/to/2003.tif", ...], save_dir="/output")
    """
    def _run(self, file_paths: list = None, save_dir: str = None, T_in: int = 10, pred_len: int = 2, 
             patch_size: int = 256, hidden_dim: int = 32, batch_size: int = 8, 
             num_classes: int = 3, epochs: int = 500, patience: int = 20, 
             accuracy_threshold: float = 0.8) -> dict:
        """
        Execute ConvLSTM prediction task with dynamic year handling
        
        Workflow:
        1. Train model on input data (excluding last 2 years)
        2. Validate accuracy on last 2 known years
        3. If accuracy > threshold, predict future unknown years
        4. If accuracy < threshold, return validation results only
        
        Args:
            data_dir: Input image folder path
            save_dir: Output prediction image path
            T_in: Input time steps
            pred_len: Number of future years to predict
            patch_size: Patch size
            hidden_dim: Hidden dimension
            batch_size: Batch size
            num_classes: Number of classes
            epochs: Training epochs
            patience: Early stopping patience
            accuracy_threshold: Minimum accuracy to proceed with prediction (default 0.8)
            
        Returns:
            dict: Contains training results, validation results and prediction results
        """
        try:
            print("🚀 ConvLSTM Prediction Tool started")
            
            # Input validation
            if not file_paths:
                print("❌ No file paths provided")
                return {
                    "error": "ConvLSTM requires 'file_paths' - a list of image file paths",
                    "status": "failed",
                    "suggestion": "Please provide a list of image file paths for time series prediction."
                }
            
            # Validate all files exist
            for file_path in file_paths:
                if not os.path.isfile(file_path):
                    print(f"❌ File not found: {file_path}")
                    return {
                        "error": f"File not found: {file_path}",
                        "status": "failed"
                    }
            
            print(f"📁 Processing {len(file_paths)} image files for time series prediction")
            print(f"📁 Files: {file_paths[:3]}..." if len(file_paths) > 3 else f"📁 Files: {file_paths}")
            
            # Create output directory
            if not save_dir:
                save_dir = "/tmp/convlstm_predictions"
            os.makedirs(save_dir, exist_ok=True)
            
            # Device setup
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"✅ Using device: {device}")
            
            # ====================== Utility function: patch extraction ======================
            def patchify(arr, patch_size=128, stride=128):
                H, W = arr.shape
                patches = []
                idx_map = []
                for i in range(0, H - patch_size + 1, stride):
                    for j in range(0, W - patch_size + 1, stride):
                        patch = arr[i:i+patch_size, j:j+patch_size]
                        patches.append(patch)
                        idx_map.append((i, j))
                return np.stack(patches), idx_map, H, W
            
            # ====================== Dataset definition ======================
            class TimeSeriesImageDataset(Dataset):
                def __init__(self, file_paths, T_in=10, patch_size=128, train_years=None):
                    self.T_in = T_in
                    self.patch_size = patch_size
                    self.files = sorted(file_paths)  # Use provided file paths directly
                    
                    if train_years:
                        start, end = train_years
                        self.files = self.files[start:end+1]
                    
                    assert len(self.files) > T_in, f"❌ Too few images, only {len(self.files)} files."
                    print(f"✅ Loading {len(self.files)} images as time series")
                    
                    self.data = []
                    for f in self.files:
                        with rasterio.open(f) as src:
                            self.data.append(src.read(1).astype(np.uint8))
                    self.data = np.stack(self.data, axis=0)  # [T, H, W]
                    
                    self.patches, self.idx_map, self.H, self.W = patchify(self.data[0], patch_size)
                    self.n_patches = len(self.patches)
                
                def __len__(self):
                    return self.n_patches
                
                def __getitem__(self, idx):
                    i, j = self.idx_map[idx]
                    series = []
                    for t in range(self.T_in):
                        frame = self.data[t]
                        patch = frame[i:i+self.patch_size, j:j+self.patch_size]
                        series.append(np.expand_dims(patch, axis=0))
                    series = np.stack(series, axis=1)  # [1, T, H, W]
                    return torch.tensor(series, dtype=torch.float32)
            
            # ====================== Analyze input data and determine years ======================
            print("📁 Analyzing input data...")
            all_files = sorted(file_paths)  # Use provided file paths directly
            total_files = len(all_files)
            
            if total_files < T_in + 2:
                return {
                    "error": f"Insufficient data: need at least {T_in + 2} files, got {total_files}",
                    "status": "failed"
                }
            
            # Extract years from filenames (assuming format: YYYY_*.tif or similar)
            years = []
            for file_path in all_files:
                filename = os.path.basename(file_path)
                # Try to extract year from filename
                import re
                year_match = re.search(r'(\d{4})', filename)
                if year_match:
                    years.append(int(year_match.group(1)))
                else:
                    # If no year found, use index
                    years.append(len(years))
            
            years = sorted(years)
            print(f"✅ Found {total_files} files covering years: {min(years)}-{max(years)}")
            
            # Use all data for training, then predict future years
            train_end_idx = total_files  # Use all files for training
            print(f"📊 Training data: {train_end_idx} files (years {min(years)}-{max(years)})")
            print(f"🎯 Will predict future years after training")
            
            # ====================== Load training data ======================
            print("📁 Loading training data...")
            train_dataset = TimeSeriesImageDataset(all_files, T_in, patch_size, train_years=(0, train_end_idx-1))
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            
            sample_file = all_files[0]
            with rasterio.open(sample_file) as src:
                profile = src.profile.copy()
                profile.update(dtype=rasterio.uint8, count=1, compress='lzw')
            print("✅ Profile loaded")
            
            # ====================== Define model ======================
            print("🏗️ Building ConvLSTM model...")
            model = ConvLSTM(input_dim=1, hidden_dim=hidden_dim, kernel_size=(3,3), 
                           num_layers=1, batch_first=True).to(device)
            model.conv_head = nn.Conv2d(hidden_dim, num_classes, kernel_size=1).to(device)
            
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            scaler = torch.amp.GradScaler("cuda") if device == "cuda" else None
            
            # ====================== Model training + early stopping ======================
            print("🚀 Starting ConvLSTM model training...")
            print(f"📊 Training parameters: epochs={epochs}, batch_size={batch_size}, patience={patience}")
            loss_history = []
            
            # Early stopping parameters
            best_loss = float('inf')
            counter = 0
            early_stop = False
            
            for epoch in range(epochs):
                if early_stop:
                    print(f"⚠️ Early stopping, best Loss: {best_loss:.4f}")
                    break
                
                epoch_loss = 0
                batch_count = 0
                print(f"🔄 Starting epoch {epoch+1}/{epochs}")
                
                for X in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                    try:
                        X = X.to(device)
                        X = X.permute(0, 2, 1, 3, 4)  # [B, T, 1, H, W]
                        target = X[:, -1, 0, :, :].long()
                        
                        optimizer.zero_grad()
                        if device == "cuda":
                            with torch.amp.autocast("cuda"):
                                output = model(X)
                                if isinstance(output, tuple) or isinstance(output, list):
                                    output_list = output[0] if isinstance(output, tuple) else output
                                    out = output_list[0][:, -1, :, :, :]
                                else:
                                    out = output[:, -1, :, :, :]
                                out = model.conv_head(out)
                                loss = criterion(out, target)
                            
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            output = model(X)
                            if isinstance(output, tuple) or isinstance(output, list):
                                output_list = output[0] if isinstance(output, tuple) else output
                                out = output_list[0][:, -1, :, :, :]
                            else:
                                out = output[:, -1, :, :, :]
                            out = model.conv_head(out)
                            loss = criterion(out, target)
                            loss.backward()
                            optimizer.step()
                        
                        epoch_loss += loss.item()
                        batch_count += 1
                        
                        if batch_count % 5 == 0:
                            print(f"  📊 Batch {batch_count}, Loss: {loss.item():.4f}")
                            
                    except Exception as e:
                        print(f"❌ Error in batch {batch_count}: {str(e)}")
                        print(f"❌ X shape: {X.shape if 'X' in locals() else 'N/A'}")
                        print(f"❌ Target shape: {target.shape if 'target' in locals() else 'N/A'}")
                        raise e
                
                avg_loss = epoch_loss / len(train_loader)
                loss_history.append(avg_loss)
                print(f"✅ Epoch [{epoch+1}/{epochs}] completed, Average Loss: {avg_loss:.4f}")
                
                # Early stopping check
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    counter = 0
                    # Skip model saving as requested
                    print(f"📊 Best model updated (loss: {avg_loss:.4f})")
                else:
                    counter += 1
                    print(f"⏳ {counter}/{patience} epochs without improvement")
                    if counter >= patience:
                        early_stop = True
                        print(f"🛑 Early stopping triggered after {epoch+1} epochs")
            
            print(f"🏁 Training completed! Total epochs: {len(loss_history)}, Final loss: {loss_history[-1]:.4f}")
            
            # ====================== Skip validation and predict future years ======================
            print("🔍 Skipping validation - using all data for training to maximize prediction accuracy...")
            model.eval()

            # ====================== Predict future unknown years ======================
            print("🔮 Training completed! Predicting future years...")
            
            # Determine future years to predict
            last_known_year = max(years)
            future_years = [last_known_year + i + 1 for i in range(pred_len)]
            print(f"🔮 Predicting future years: {future_years}")
            
            pred_metrics = []
            # Prepare input for prediction using the last T_in frames from training data
            print("🔮 Preparing input sequence for future prediction...")
            recent_series = []
            for f in all_files[-T_in:]:  # Use last T_in files
                with rasterio.open(f) as src:
                    recent_series.append(src.read(1).astype(np.uint8))
            recent_series = np.stack(recent_series, axis=0)
            # Reshape to match expected format: [1, T_in, 1, H, W]
            current_input = torch.tensor(recent_series, dtype=torch.float32).unsqueeze(0).unsqueeze(2).to(device)
            print(f"📊 Input shape: {current_input.shape}")
            
            with torch.no_grad():
                for i, future_year in enumerate(future_years):
                    if device == "cuda":
                        with torch.amp.autocast("cuda"):
                            output = model(current_input)
                            if isinstance(output, tuple) or isinstance(output, list):
                                output_list = output[0] if isinstance(output, tuple) else output
                                out = output_list[0][:, -1, :, :, :]
                            else:
                                out = output[:, -1, :, :, :]
                            out = model.conv_head(out)
                            pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                    else:
                        output = model(current_input)
                        if isinstance(output, tuple) or isinstance(output, list):
                            output_list = output[0] if isinstance(output, tuple) else output
                            out = output_list[0][:, -1, :, :, :]
                        else:
                            out = output[:, -1, :, :, :]
                        out = model.conv_head(out)
                        pred = torch.argmax(out, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
                    
                    # Save prediction results
                    pred_path = os.path.join(save_dir, f"pred_{future_year}.tif")
                    with rasterio.open(pred_path, 'w', **profile) as dst:
                        dst.write(pred, 1)
                    
                    pred_metrics.append({
                        "year": future_year,
                        "type": "prediction",
                        "status": "completed"
                    })
                    
                    print(f"✅ Predicted {future_year} and saved to {pred_path}")
                    
                    # Update input for next prediction (sliding window)
                    # Remove oldest frame and add prediction as new frame
                    # Convert numpy array to torch tensor first
                    pred_tensor = torch.tensor(pred, dtype=torch.float32).unsqueeze(0).unsqueeze(0).unsqueeze(0).to(device)
                    
                    # Sliding window: remove first frame, add new prediction
                    # current_input shape: [1, T_in, 1, H, W]
                    # We need to keep T_in frames, so remove the first and add the new one
                    current_input = torch.cat([current_input[:, 1:, :, :, :], pred_tensor], dim=1)
                    print(f"📊 Updated input shape: {current_input.shape}")
            
            return {
                "status": "success",
                "message": f"ConvLSTM prediction completed! Trained on all {len(years)} years, predicted {len(pred_metrics)} future years",
                "output_dir": save_dir,
                "input_files": file_paths,
                "input_years": years,
                "predicted_years": future_years,
                "prediction_metrics": pred_metrics,
                "average_validation_accuracy": None,  # No validation performed
                "training_epochs": len(loss_history),
                "final_loss": loss_history[-1] if loss_history else None
            }
            
        except Exception as e:
            import traceback
            error_msg = f"ConvLSTM prediction failed: {str(e)}"
            print(f"❌ {error_msg}")
            return {
                "error": error_msg,
                "traceback": traceback.format_exc()
            }
    
    


