"""
NeuroSAM 3: Medical Image Segmentation App
A Gradio app for segmenting medical images (CT/MRI) using SAM 3
"""

import os
import tempfile
import zipfile
import io
from datetime import datetime
import gradio as gr
import torch
import pydicom
import numpy as np
from PIL import Image, ImageEnhance
from transformers import AutoImageProcessor, AutoModel
import matplotlib.pyplot as plt

# Hugging Face Token (must be set as HF_TOKEN environment variable in Space settings)
hf_token = os.getenv("HF_TOKEN")
if not hf_token:
    raise ValueError("HF_TOKEN environment variable is required. Please set it in Space settings.")

# Login to Hugging Face Hub
try:
    from huggingface_hub import login
    login(token=hf_token, add_to_git_credential=False)
except Exception as e:
    print(f"⚠️ Could not login to HF Hub (non-critical): {e}")

# Load SAM 3 Model
print("🧠 Loading SAM 3 Model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = None
processor = None

try:
    processor = AutoImageProcessor.from_pretrained("facebook/sam3", token=hf_token)
    model = AutoModel.from_pretrained("facebook/sam3", token=hf_token)
    model = model.to(device)
    model.eval()
    print("✅ Model Loaded Successfully!")
except Exception as e:
    print(f"⚠️ Model Load Warning: {e}")
    print("Ensure you have:")
    print("  1. The correct HuggingFace model name/identifier")
    print("  2. Access permissions for the SAM 3 model")
    print("  3. Valid Hugging Face token")
    print("  4. Latest transformers version (>=4.45.0)")

# Create Sample DICOM File for Demo
demo_dicom_path = "demo_brain_mri.dcm"
demo_file_available = False

try:
    from pydicom.data import get_testdata_file
    test_file = get_testdata_file("MR_small.dcm")
    if test_file and os.path.exists(test_file):
        import shutil
        shutil.copy(test_file, demo_dicom_path)
        demo_file_available = True
        print(f"✅ Demo file ready: {demo_dicom_path}")
except:
    try:
        # Create synthetic DICOM file
        from pydicom.dataset import FileDataset, FileMetaDataset
        from pydicom.uid import generate_uid
        from datetime import datetime
        
        synthetic_image = np.random.randint(0, 255, (256, 256), dtype=np.uint16)
        center_x, center_y = 128, 128
        y, x = np.ogrid[:256, :256]
        mask = (x - center_x)**2 + (y - center_y)**2 <= 100**2
        synthetic_image[mask] = np.clip(synthetic_image[mask] + 50, 0, 255)
        
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.4'
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = '1.2.840.10008.1.2.1'
        
        ds = FileDataset(demo_dicom_path, {}, file_meta=file_meta, preamble=b"\x00" * 128)
        ds.PatientName = "Demo^Patient"
        ds.PatientID = "DEMO001"
        ds.Modality = "MR"
        ds.Rows = 256
        ds.Columns = 256
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.SamplesPerPixel = 1
        ds.PixelRepresentation = 0
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelSpacing = [1.0, 1.0]
        ds.RescaleIntercept = "0"
        ds.RescaleSlope = "1"
        ds.PixelData = synthetic_image.tobytes()
        
        ds.save_as(demo_dicom_path, write_like_original=False)
        demo_file_available = True
        print(f"✅ Synthetic demo file created: {demo_dicom_path}")
    except Exception as e:
        print(f"⚠️ Could not create demo file: {e}")

def compare_with_ground_truth(pred_mask, gt_mask_path):
    """Compare SAM 3 prediction with ground truth mask and return comparison metrics."""
    try:
        gt_mask = Image.open(gt_mask_path)
        gt_array = np.array(gt_mask.convert('L')) > 127  # Binarize
        
        # Resize prediction mask to match ground truth if needed
        if pred_mask.shape != gt_array.shape:
            from PIL import Image as PILImage
            pred_pil = PILImage.fromarray((pred_mask * 255).astype(np.uint8))
            pred_pil = pred_pil.resize(gt_mask.size, PILImage.NEAREST)
            pred_mask = np.array(pred_pil) > 127
        
        # Calculate metrics
        intersection = np.logical_and(pred_mask, gt_array).sum()
        union = np.logical_or(pred_mask, gt_array).sum()
        dice_score = (2.0 * intersection) / (pred_mask.sum() + gt_array.sum()) if (pred_mask.sum() + gt_array.sum()) > 0 else 0.0
        iou_score = intersection / union if union > 0 else 0.0
        
        # Create comparison visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(pred_mask, cmap='spring')
        axes[0].set_title('SAM 3 Prediction')
        axes[0].axis('off')
        
        axes[1].imshow(gt_array, cmap='cool')
        axes[1].set_title('Ground Truth')
        axes[1].axis('off')
        
        # Overlay comparison
        comparison = np.zeros((*pred_mask.shape, 3))
        comparison[pred_mask & gt_array] = [0, 1, 0]  # Green: True Positive
        comparison[pred_mask & ~gt_array] = [1, 0, 0]  # Red: False Positive
        comparison[~pred_mask & gt_array] = [0, 0, 1]  # Blue: False Negative
        
        axes[2].imshow(comparison)
        axes[2].set_title(f'Comparison\nDice: {dice_score:.3f}, IoU: {iou_score:.3f}')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        output_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
        output_path = output_file.name
        output_file.close()
        
        plt.savefig(output_path, bbox_inches='tight', dpi=100)
        plt.close()
        
        return output_path, dice_score, iou_score
    except Exception as e:
        print(f"⚠️ Error comparing with ground truth: {e}")
        return None, 0.0, 0.0

def process_medical_image(image_file, prompt_text, modality, window_type, return_mask=False):
    """Process a DICOM or standard image file (PNG/JPG) and perform segmentation using SAM 3.
    
    Args:
        image_file: Path to image file
        prompt_text: Text prompt for segmentation
        modality: CT or MRI
        window_type: Windowing strategy
        return_mask: If True, also return the binary mask array
    
    Returns:
        Path to output image, and optionally the mask array
    """
    if model is None or processor is None:
        print("❌ Error: Model not loaded.")
        return None
    
    if image_file is None:
        return None
    
    if not prompt_text or not prompt_text.strip():
        prompt_text = "brain"
    
    try:
        file_path = image_file if isinstance(image_file, str) else str(image_file)
        
        if not os.path.exists(file_path):
            print(f"❌ Error: File not found at {file_path}")
            return None
        
        # Detect file type
        file_ext = os.path.splitext(file_path)[1].lower()
        is_dicom = file_ext == '.dcm'
        
        if is_dicom:
            # Process DICOM file
            ds = pydicom.dcmread(file_path)
            
            if not hasattr(ds, 'pixel_array'):
                print("❌ Error: DICOM file does not contain pixel data.")
                return None
            
            raw = ds.pixel_array.astype(np.float32)
            slope = getattr(ds, 'RescaleSlope', 1)
            intercept = getattr(ds, 'RescaleIntercept', 0)
            img_hu = raw * slope + intercept

            # Apply Windowing
            if modality == "CT":
                if window_type == "Brain (Grey Matter)":
                    level, width = 40, 80
                elif window_type == "Bone (Skull)":
                    level, width = 500, 2000
                else:
                    level, width = 40, 400
                img_min = level - (width / 2)
                img_max = level + (width / 2)
            else:  # MRI
                img_min = np.percentile(img_hu, 1)
                img_max = np.percentile(img_hu, 99)

            img_range = img_max - img_min
            if img_range <= 0:
                img_min = np.min(img_hu)
                img_max = np.max(img_hu)
                img_range = img_max - img_min
                if img_range <= 0:
                    return None

            img_windowed = (img_hu - img_min) / img_range
            img_windowed = np.clip(img_windowed, 0, 1)
            
            img_uint8 = (img_windowed * 255).astype(np.uint8)
            
            if len(img_uint8.shape) == 2:
                pil_image = Image.fromarray(img_uint8).convert('RGB')
            else:
                pil_image = Image.fromarray(img_uint8)
        else:
            # Process standard image file (PNG, JPG, etc.)
            pil_image = Image.open(file_path)
            
            # Convert to RGB if needed
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Convert to numpy for normalization
            img_array = np.array(pil_image)
            
            # Handle grayscale images
            if len(img_array.shape) == 2:
                img_array = np.stack([img_array] * 3, axis=-1)
            
            # Normalize image (percentile-based for MRI-like processing)
            img_float = img_array.astype(np.float32)
            if modality == "CT":
                # For CT-like processing, use windowing
                if window_type == "Brain (Grey Matter)":
                    level, width = 40, 80
                elif window_type == "Bone (Skull)":
                    level, width = 500, 2000
                else:
                    level, width = 40, 400
                img_min = level - (width / 2)
                img_max = level + (width / 2)
            else:  # MRI - use percentile normalization
                img_min = np.percentile(img_float, 1)
                img_max = np.percentile(img_float, 99)
            
            img_range = img_max - img_min
            if img_range <= 0:
                img_min = np.min(img_float)
                img_max = np.max(img_float)
                img_range = img_max - img_min
                if img_range <= 0:
                    return None
            
            img_normalized = (img_float - img_min) / img_range
            img_normalized = np.clip(img_normalized, 0, 1)
            img_uint8 = (img_normalized * 255).astype(np.uint8)
            
            pil_image = Image.fromarray(img_uint8.astype(np.uint8))

        # Run SAM 3 Inference
        try:
            # Prepare inputs
            inputs = processor(images=pil_image, text=prompt_text, return_tensors="pt")
            # Move inputs to device
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
            
            # Extract masks from outputs - handle different output formats
            masks = None
            if hasattr(outputs, 'pred_masks'):
                masks = outputs.pred_masks
            elif isinstance(outputs, dict):
                # Try common mask keys
                masks = outputs.get('pred_masks') or outputs.get('masks') or outputs.get('segmentation_masks')
                if masks is None and len(outputs) > 0:
                    # Get first tensor value if no standard key found
                    first_value = list(outputs.values())[0]
                    if isinstance(first_value, torch.Tensor) and len(first_value.shape) >= 2:
                        masks = first_value
            elif isinstance(outputs, (list, tuple)) and len(outputs) > 0:
                masks = outputs[0]
            else:
                masks = outputs
            
            # Convert to numpy and process
            if masks is not None:
                if isinstance(masks, torch.Tensor):
                    masks = masks.cpu().numpy()
                
                # Handle batch dimension if present
                if len(masks.shape) == 4:  # [batch, num_masks, H, W]
                    masks = masks[0]  # Take first batch
                elif len(masks.shape) == 3:  # [num_masks, H, W] or [H, W, channels]
                    if masks.shape[0] < masks.shape[-1]:  # Likely [num_masks, H, W]
                        masks = masks  # Keep as is
                    else:  # Likely [H, W, channels]
                        masks = masks[..., 0] if masks.shape[-1] == 1 else masks
                
                # Ensure boolean mask - threshold if needed
                if masks.dtype != bool:
                    if len(masks.shape) == 3:  # Multiple masks
                        masks = masks > 0.5
                        # Combine all masks into one
                        masks = np.any(masks, axis=0)
                    else:  # Single mask
                        masks = masks > 0.5
                
                results = {'masks': masks}
            else:
                print("⚠️ Warning: No masks found in model output")
                results = {'masks': None}
                
        except Exception as e:
            print(f"❌ Error during model inference: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # Draw Masks on Image
        plt.figure(figsize=(10, 10))
        plt.imshow(pil_image)
        
        final_mask = None
        if 'masks' in results and results['masks'] is not None:
            masks = results['masks']
            # Handle different mask formats
            if isinstance(masks, np.ndarray):
                if len(masks.shape) == 3:  # Multiple masks [num_masks, H, W]
                    final_mask = np.any(masks, axis=0)
                elif len(masks.shape) == 2:  # Single mask [H, W]
                    final_mask = masks
                else:
                    print(f"⚠️ Warning: Unexpected mask shape: {masks.shape}")
                    final_mask = None
                
                if final_mask is not None:
                    plt.imshow(final_mask, alpha=0.5, cmap='spring')
                else:
                    print("⚠️ Warning: Could not process mask format.")
            else:
                print(f"⚠️ Warning: Masks is not a numpy array: {type(masks)}")
        else:
            print("⚠️ Warning: No masks in results.")
        
        plt.axis('off')
        plt.title(f"Segmentation: {prompt_text}", fontsize=12, pad=10)
        
        output_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
        output_path = output_file.name
        output_file.close()
        
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=100)
        plt.close()
        
        if return_mask:
            return output_path, final_mask
        return output_path
        
    except pydicom.errors.InvalidDicomError as e:
        print(f"❌ Error: Invalid DICOM file format. {e}")
        return None
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        import traceback
        traceback.print_exc()
        return None

def process_medical_image_enhanced(image_file, prompt_text, modality, window_type, 
                                   brightness=1.0, contrast=1.0, colormap='spring', 
                                   transparency=0.5, return_mask=False):
    """Enhanced version of process_medical_image with image adjustments and visualization options.
    
    Args:
        image_file: Path to image file
        prompt_text: Text prompt for segmentation
        modality: CT or MRI
        window_type: Windowing strategy
        brightness: Brightness multiplier (0.5-2.0)
        contrast: Contrast multiplier (0.5-2.0)
        colormap: Matplotlib colormap name
        transparency: Mask overlay transparency (0.0-1.0)
        return_mask: If True, also return the binary mask array
    
    Returns:
        Path to output image, and optionally the mask array
    """
    if model is None or processor is None:
        print("❌ Error: Model not loaded.")
        return None
    
    if image_file is None:
        return None
    
    if not prompt_text or not prompt_text.strip():
        prompt_text = "brain"
    
    try:
        file_path = image_file if isinstance(image_file, str) else str(image_file)
        
        if not os.path.exists(file_path):
            print(f"❌ Error: File not found at {file_path}")
            return None
        
        # Detect file type
        file_ext = os.path.splitext(file_path)[1].lower()
        is_dicom = file_ext == '.dcm'
        
        if is_dicom:
            # Process DICOM file
            ds = pydicom.dcmread(file_path)
            
            if not hasattr(ds, 'pixel_array'):
                print("❌ Error: DICOM file does not contain pixel data.")
                return None
            
            raw = ds.pixel_array.astype(np.float32)
            slope = getattr(ds, 'RescaleSlope', 1)
            intercept = getattr(ds, 'RescaleIntercept', 0)
            img_hu = raw * slope + intercept

            # Apply Windowing
            if modality == "CT":
                if window_type == "Brain (Grey Matter)":
                    level, width = 40, 80
                elif window_type == "Bone (Skull)":
                    level, width = 500, 2000
                else:
                    level, width = 40, 400
                img_min = level - (width / 2)
                img_max = level + (width / 2)
            else:  # MRI
                img_min = np.percentile(img_hu, 1)
                img_max = np.percentile(img_hu, 99)

            img_range = img_max - img_min
            if img_range <= 0:
                img_min = np.min(img_hu)
                img_max = np.max(img_hu)
                img_range = img_max - img_min
                if img_range <= 0:
                    return None

            img_windowed = (img_hu - img_min) / img_range
            img_windowed = np.clip(img_windowed, 0, 1)
            
            img_uint8 = (img_windowed * 255).astype(np.uint8)
            
            if len(img_uint8.shape) == 2:
                pil_image = Image.fromarray(img_uint8).convert('RGB')
            else:
                pil_image = Image.fromarray(img_uint8)
        else:
            # Process standard image file (PNG, JPG, etc.)
            pil_image = Image.open(file_path)
            
            # Convert to RGB if needed
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Convert to numpy for normalization
            img_array = np.array(pil_image)
            
            # Handle grayscale images
            if len(img_array.shape) == 2:
                img_array = np.stack([img_array] * 3, axis=-1)
            
            # Normalize image (percentile-based for MRI-like processing)
            img_float = img_array.astype(np.float32)
            if modality == "CT":
                # For CT-like processing, use windowing
                if window_type == "Brain (Grey Matter)":
                    level, width = 40, 80
                elif window_type == "Bone (Skull)":
                    level, width = 500, 2000
                else:
                    level, width = 40, 400
                img_min = level - (width / 2)
                img_max = level + (width / 2)
            else:  # MRI - use percentile normalization
                img_min = np.percentile(img_float, 1)
                img_max = np.percentile(img_float, 99)
            
            img_range = img_max - img_min
            if img_range <= 0:
                img_min = np.min(img_float)
                img_max = np.max(img_float)
                img_range = img_max - img_min
                if img_range <= 0:
                    return None
            
            img_normalized = (img_float - img_min) / img_range
            img_normalized = np.clip(img_normalized, 0, 1)
            img_uint8 = (img_normalized * 255).astype(np.uint8)
            
            pil_image = Image.fromarray(img_uint8.astype(np.uint8))
        
        # Apply brightness and contrast adjustments
        enhancer = ImageEnhance.Brightness(pil_image)
        pil_image = enhancer.enhance(brightness)
        enhancer = ImageEnhance.Contrast(pil_image)
        pil_image = enhancer.enhance(contrast)

        # Run SAM 3 Inference
        try:
            # Prepare inputs
            inputs = processor(images=pil_image, text=prompt_text, return_tensors="pt")
            # Move inputs to device
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
            
            # Extract masks from outputs - handle different output formats
            masks = None
            if hasattr(outputs, 'pred_masks'):
                masks = outputs.pred_masks
            elif isinstance(outputs, dict):
                # Try common mask keys
                masks = outputs.get('pred_masks') or outputs.get('masks') or outputs.get('segmentation_masks')
                if masks is None and len(outputs) > 0:
                    # Get first tensor value if no standard key found
                    first_value = list(outputs.values())[0]
                    if isinstance(first_value, torch.Tensor) and len(first_value.shape) >= 2:
                        masks = first_value
            elif isinstance(outputs, (list, tuple)) and len(outputs) > 0:
                masks = outputs[0]
            else:
                masks = outputs
            
            # Convert to numpy and process
            if masks is not None:
                if isinstance(masks, torch.Tensor):
                    masks = masks.cpu().numpy()
                
                # Handle batch dimension if present
                if len(masks.shape) == 4:  # [batch, num_masks, H, W]
                    masks = masks[0]  # Take first batch
                elif len(masks.shape) == 3:  # [num_masks, H, W] or [H, W, channels]
                    if masks.shape[0] < masks.shape[-1]:  # Likely [num_masks, H, W]
                        masks = masks  # Keep as is
                    else:  # Likely [H, W, channels]
                        masks = masks[..., 0] if masks.shape[-1] == 1 else masks
                
                # Ensure boolean mask - threshold if needed
                if masks.dtype != bool:
                    if len(masks.shape) == 3:  # Multiple masks
                        masks = masks > 0.5
                        # Combine all masks into one
                        masks = np.any(masks, axis=0)
                    else:  # Single mask
                        masks = masks > 0.5
                
                results = {'masks': masks}
            else:
                print("⚠️ Warning: No masks found in model output")
                results = {'masks': None}
                
        except Exception as e:
            print(f"❌ Error during model inference: {e}")
            import traceback
            traceback.print_exc()
            return None
        
        # Draw Masks on Image with enhanced visualization
        plt.figure(figsize=(10, 10))
        plt.imshow(pil_image)
        
        final_mask = None
        if 'masks' in results and results['masks'] is not None:
            masks = results['masks']
            # Handle different mask formats
            if isinstance(masks, np.ndarray):
                if len(masks.shape) == 3:  # Multiple masks [num_masks, H, W]
                    final_mask = np.any(masks, axis=0)
                elif len(masks.shape) == 2:  # Single mask [H, W]
                    final_mask = masks
                else:
                    print(f"⚠️ Warning: Unexpected mask shape: {masks.shape}")
                    final_mask = None
                
                if final_mask is not None:
                    plt.imshow(final_mask, alpha=transparency, cmap=colormap)
                else:
                    print("⚠️ Warning: Could not process mask format.")
            else:
                print(f"⚠️ Warning: Masks is not a numpy array: {type(masks)}")
        else:
            print("⚠️ Warning: No masks in results.")
        
        plt.axis('off')
        plt.title(f"Segmentation: {prompt_text}", fontsize=12, pad=10)
        
        output_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
        output_path = output_file.name
        output_file.close()
        
        plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=100)
        plt.close()
        
        if return_mask:
            return output_path, final_mask
        return output_path
        
    except pydicom.errors.InvalidDicomError as e:
        print(f"❌ Error: Invalid DICOM file format. {e}")
        return None
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        import traceback
        traceback.print_exc()
        return None

def process_with_progress(image_file, prompt_text, modality, window_type, 
                          brightness=1.0, contrast=1.0, colormap='spring', 
                          transparency=0.5, progress=gr.Progress()):
    """Process with progress indicator."""
    if model is None or processor is None:
        return None, "❌ Error: Model not loaded.", ""
    
    if image_file is None:
        return None, "⚠️ Please upload a medical image file.", ""
    
    progress(0, desc="Starting...")
    progress(0.1, desc="Reading image...")
    
    result = process_medical_image_enhanced(
        image_file, prompt_text, modality, window_type,
        brightness, contrast, colormap, transparency
    )
    
    progress(0.8, desc="Processing segmentation...")
    
    if result is None:
        progress(1.0, desc="Failed!")
        return None, "❌ Processing failed. Check console for error details.", ""
    
    progress(1.0, desc="Complete!")
    
    # Calculate metrics
    metrics = f"Prompt: {prompt_text}\nModality: {modality}\nProcessed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    
    return result, "✅ Segmentation complete!", metrics

def create_downloadable_result(output_path, prompt_text):
    """Create a downloadable file with metadata."""
    return output_path  # Gradio File component handles downloads automatically

def process_batch_enhanced(image_files, prompt_text, modality, window_type,
                          brightness=1.0, contrast=1.0, colormap='spring',
                          transparency=0.5, progress=gr.Progress()):
    """Process multiple images with enhanced features and create ZIP download."""
    if model is None or processor is None:
        return [], None, "❌ Error: Model not loaded."
    
    if not image_files:
        return [], None, "⚠️ Please upload medical image files."
    
    # Handle single file or list of files
    if isinstance(image_files, str):
        image_files = [image_files]
    
    results = []
    total = len(image_files)
    
    for idx, image_file in enumerate(image_files):
        if image_file is None:
            continue
        
        progress((idx + 1) / total, desc=f"Processing image {idx + 1}/{total}...")
        
        result = process_medical_image_enhanced(
            image_file, prompt_text, modality, window_type,
            brightness, contrast, colormap, transparency
        )
        
        if result:
            results.append(result)
    
    if not results:
        return [], None, "❌ No images were processed successfully."
    
    # Create ZIP file with all results
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for idx, result_path in enumerate(results):
            if os.path.exists(result_path):
                filename = f"segmentation_{idx + 1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                zip_file.write(result_path, filename)
    
    zip_buffer.seek(0)
    zip_path = tempfile.NamedTemporaryFile(delete=False, suffix='.zip')
    zip_path.write(zip_buffer.read())
    zip_path.close()
    
    status = f"✅ Processed {len(results)}/{total} images successfully!\nZIP file ready for download."
    return results, zip_path.name, status

# Create Gradio Interface
demo_file_path = demo_dicom_path if demo_file_available and os.path.exists(demo_dicom_path) else None

def load_demo_file():
    """Load the demo DICOM file."""
    if demo_file_path and os.path.exists(demo_file_path):
        return demo_file_path, f"✅ Demo file loaded: {demo_file_path}\nReady to segment!"
    else:
        return None, "⚠️ Demo file not found. Please upload a medical image file (DICOM, PNG, or JPG)."

def process_with_status(image_file, prompt_text, modality, window_type):
    """Wrapper function to update status during processing."""
    if model is None or processor is None:
        return None, "❌ Error: Model not loaded."
    
    if image_file is None:
        return None, "⚠️ Please upload a medical image file (DICOM, PNG, or JPG) or load the demo file."
    
    result = process_medical_image(image_file, prompt_text, modality, window_type)
    
    if result is None:
        return None, "❌ Processing failed. Check console for error details."
    else:
        return result, "✅ Segmentation complete!"

def process_with_ground_truth(image_file, gt_mask_file, prompt_text, modality, window_type):
    """Process image and compare with ground truth segmentation mask."""
    if model is None or processor is None:
        return None, None, 0.0, 0.0, "❌ Error: Model not loaded."
    
    if image_file is None:
        return None, None, 0.0, 0.0, "⚠️ Please upload a medical image file."
    
    if gt_mask_file is None:
        return None, None, 0.0, 0.0, "⚠️ Please upload a ground truth mask file."
    
    # Process image and get mask
    result, pred_mask = process_medical_image(image_file, prompt_text, modality, window_type, return_mask=True)
    
    if result is None or pred_mask is None:
        return None, None, 0.0, 0.0, "❌ Processing failed. Check console for error details."
    
    # Compare with ground truth
    comparison_path, dice_score, iou_score = compare_with_ground_truth(pred_mask, gt_mask_file)
    
    if comparison_path:
        status = f"✅ Segmentation complete!\nDice Score: {dice_score:.3f}\nIoU Score: {iou_score:.3f}"
        return result, comparison_path, dice_score, iou_score, status
    else:
        return result, None, 0.0, 0.0, "✅ Segmentation complete, but comparison failed."

def process_sequence(image_files, prompt_text, modality, window_type):
    """Process multiple images from the same subject and return gallery of results."""
    if model is None or processor is None:
        return [], "❌ Error: Model not loaded."
    
    if not image_files:
        return [], "⚠️ Please upload medical image files (DICOM, PNG, or JPG)."
    
    # Handle single file or list of files
    if isinstance(image_files, str):
        image_files = [image_files]
    
    results = []
    status_messages = []
    
    for idx, image_file in enumerate(image_files):
        if image_file is None:
            continue
            
        status_msg = f"Processing image {idx + 1}/{len(image_files)}..."
        status_messages.append(status_msg)
        
        result = process_medical_image(image_file, prompt_text, modality, window_type)
        
        if result:
            results.append(result)
            status_messages.append(f"✅ Image {idx + 1} segmented successfully")
        else:
            status_messages.append(f"❌ Failed to process image {idx + 1}")
    
    if results:
        status = f"✅ Processed {len(results)}/{len(image_files)} images successfully!\n" + "\n".join(status_messages)
        return results, status
    else:
        return [], "❌ No images were processed successfully. Check console for error details."

# Store processed results for interactive viewer
processed_results_cache = {}

def extract_subject_id(file_path):
    """Extract subject/patient ID from file path.
    
    Common patterns:
    - Folder name: /subject_001/image.png -> subject_001
    - Filename prefix: subject_001_slice_01.png -> subject_001
    - Patient ID in filename: patient_123_slice_5.dcm -> patient_123
    - Study UID in DICOM: extract from DICOM metadata
    
    Returns:
        tuple: (subject_id, confidence_level, source)
        confidence_level: 'high' (DICOM metadata), 'medium' (folder/filename pattern), 'low' (fallback)
        source: 'dicom_patientid', 'dicom_study', 'folder', 'filename', 'fallback'
    """
    import re
    
    file_path = str(file_path)
    filename = os.path.basename(file_path)
    dir_path = os.path.dirname(file_path)
    
    # HIGHEST CONFIDENCE: DICOM metadata (most reliable)
    if file_path.lower().endswith('.dcm'):
        try:
            ds = pydicom.dcmread(file_path, stop_before_pixels=True)
            patient_id = getattr(ds, 'PatientID', None)
            if patient_id and patient_id.strip():
                return f"patient_{patient_id}", 'high', 'dicom_patientid'
            
            study_uid = getattr(ds, 'StudyInstanceUID', None)
            if study_uid:
                # Use full study UID as identifier (unique per study)
                return f"study_{study_uid}", 'high', 'dicom_study'
        except:
            pass
    
    # MEDIUM CONFIDENCE: Folder name (common in medical datasets)
    folder_name = os.path.basename(dir_path.rstrip('/'))
    if folder_name and folder_name not in ['', '.', '..']:
        # Check if folder name looks like a subject ID
        if re.match(r'(subject|patient|sub|pat|case|id)[_-]?\d+', folder_name, re.I):
            return folder_name, 'medium', 'folder'
    
    # MEDIUM CONFIDENCE: Filename pattern
    patterns = [
        (r'(subject|patient|sub|pat|case|id)[_-]?(\d+)', 'medium'),  # subject_001, patient_123
        (r'([A-Z]{2,}\d+)', 'medium'),  # BR001, MR123, etc.
    ]
    
    for pattern, confidence in patterns:
        match = re.search(pattern, filename, re.I)
        if match:
            if len(match.groups()) > 1:
                return f"{match.group(1)}_{match.group(2)}", confidence, 'filename'
            else:
                return match.group(1), confidence, 'filename'
    
    # LOW CONFIDENCE: Numeric pattern (could be slice number, not patient ID)
    numeric_match = re.search(r'(\d{3,})', filename)
    if numeric_match:
        return numeric_match.group(1), 'low', 'filename_numeric'
    
    # LOWEST CONFIDENCE: Fallback to filename
    base_name = os.path.splitext(filename)[0]
    if len(base_name) > 0:
        return base_name, 'low', 'fallback'
    
    return "unknown", 'low', 'unknown'

def group_images_by_subject(image_files):
    """Group image files by subject/patient ID.
    
    Returns:
        dict: {subject_id: {'files': [...], 'confidence': 'high/medium/low', 'sources': set(...)}}
    """
    if not image_files:
        return {}
    
    if isinstance(image_files, str):
        image_files = [image_files]
    
    # Filter out None files
    image_files = [f for f in image_files if f is not None]
    
    # Group by subject ID and track confidence
    subject_groups = {}
    for file_path in image_files:
        subject_id, confidence, source = extract_subject_id(file_path)
        
        if subject_id not in subject_groups:
            subject_groups[subject_id] = {
                'files': [],
                'confidence': confidence,
                'sources': set([source])
            }
        
        subject_groups[subject_id]['files'].append(file_path)
        subject_groups[subject_id]['sources'].add(source)
        
        # Upgrade confidence if we find high-confidence source
        if confidence == 'high' or (confidence == 'medium' and subject_groups[subject_id]['confidence'] == 'low'):
            subject_groups[subject_id]['confidence'] = confidence
    
    # Sort files within each group (by filename)
    for subject_id in subject_groups:
        subject_groups[subject_id]['files'].sort()
        subject_groups[subject_id]['sources'] = list(subject_groups[subject_id]['sources'])
    
    return subject_groups

def detect_subjects(image_files):
    """Detect and return subject groups from uploaded files."""
    if not image_files:
        return gr.Dropdown(choices=[], value=None), "No files uploaded"
    
    subject_groups = group_images_by_subject(image_files)
    
    if not subject_groups:
        return gr.Dropdown(choices=[], value=None), "No subjects detected"
    
    choices = []
    status_msg = f"✅ Detected {len(subject_groups)} subject(s):\n\n"
    
    for subject_id, info in sorted(subject_groups.items()):
        num_files = len(info['files'])
        confidence = info['confidence']
        sources = ', '.join(info['sources'])
        
        # Add confidence indicator
        if confidence == 'high':
            confidence_icon = "✅"
            confidence_text = "HIGH (DICOM metadata - very reliable)"
        elif confidence == 'medium':
            confidence_icon = "⚠️"
            confidence_text = "MEDIUM (folder/filename pattern - likely same patient)"
        else:
            confidence_icon = "⚠️⚠️"
            confidence_text = "LOW (filename-based - verify manually)"
        
        choices.append(f"{subject_id} ({num_files} slices)")
        status_msg += f"{confidence_icon} **{subject_id}**: {num_files} slices\n"
        status_msg += f"   Confidence: {confidence_text}\n"
        status_msg += f"   Source: {sources}\n\n"
    
    # Add warning for low confidence
    low_confidence_count = sum(1 for info in subject_groups.values() if info['confidence'] == 'low')
    if low_confidence_count > 0:
        status_msg += f"⚠️ **Warning**: {low_confidence_count} subject(s) detected with LOW confidence.\n"
        status_msg += "Please verify these are actually the same patient before proceeding.\n"
    
    return gr.Dropdown(choices=choices, value=choices[0] if choices else None), status_msg

def process_slices_for_viewer(image_files, selected_subject, prompt_text, modality, window_type):
    """Process all slices for selected subject and cache results for interactive viewing."""
    if model is None or processor is None:
        return None, 0, "❌ Error: Model not loaded.", "No slices loaded", gr.Dropdown(choices=[], value=None), ""
    
    if not image_files:
        return None, 0, "⚠️ Please upload medical image files.", "No slices loaded", gr.Dropdown(choices=[], value=None), ""
    
    # Group by subject
    subject_groups = group_images_by_subject(image_files)
    
    if not subject_groups:
        return None, 0, "⚠️ Could not detect subjects in uploaded files.", "No slices loaded", gr.Dropdown(choices=[], value=None), ""
    
    # Extract subject ID from selection (format: "subject_id (N slices)")
    if selected_subject:
        subject_id = selected_subject.split(" (")[0]
    else:
        # Use first subject if none selected
        subject_id = list(subject_groups.keys())[0]
    
    if subject_id not in subject_groups:
        return None, 0, f"⚠️ Subject '{subject_id}' not found.", "No slices loaded", gr.Dropdown(choices=[], value=None), ""
    
    # Get files for selected subject
    subject_info = subject_groups[subject_id]
    subject_files = subject_info['files']
    confidence = subject_info['confidence']
    
    # Add confidence warning
    confidence_warning = ""
    if confidence == 'low':
        confidence_warning = "\n⚠️ LOW CONFIDENCE: These files may not be from the same patient. Please verify!"
    elif confidence == 'medium':
        confidence_warning = "\n⚠️ MEDIUM CONFIDENCE: Likely same patient, but verify if critical."
    
    results = []
    status_messages = []
    
    for idx, image_file in enumerate(subject_files):
        status_msg = f"Processing slice {idx + 1}/{len(subject_files)}..."
        status_messages.append(status_msg)
        
        result = process_medical_image(image_file, prompt_text, modality, window_type)
        
        if result:
            results.append(result)
            status_messages.append(f"✅ Slice {idx + 1} processed")
        else:
            status_messages.append(f"❌ Failed to process slice {idx + 1}")
    
    if results:
        # Cache results with a unique key including subject ID
        cache_key = f"{subject_id}_{len(subject_files)}_{prompt_text}_{modality}"
        processed_results_cache[cache_key] = results
        
        max_slices = len(results) - 1
        status = f"✅ Processed {len(results)}/{len(subject_files)} slices for {subject_id}!\nUse slider or buttons to navigate.{confidence_warning}"
        slice_info = f"Slice 1/{len(results)} ({subject_id})"
        
        # Update subject dropdown choices
        choices = []
        for sid, info in sorted(subject_groups.items()):
            marker = "✓" if sid == subject_id else ""
            num_files = len(info['files'])
            choices.append(f"{marker} {sid} ({num_files} slices)")
        
        return results[0], max_slices, status, slice_info, gr.Dropdown(choices=choices, value=choices[0] if choices else None), f"Viewing: {subject_id}"
    else:
        return None, 0, "❌ No slices were processed successfully.", "No slices loaded", gr.Dropdown(choices=[], value=None), ""

def navigate_slice(slice_idx, image_files, selected_subject, prompt_text, modality, window_type):
    """Navigate to a specific slice in the sequence."""
    if not image_files:
        return None, "No slices loaded"
    
    # Group by subject and get selected subject's files
    subject_groups = group_images_by_subject(image_files)
    
    if selected_subject:
        subject_id = selected_subject.split(" (")[0]
    else:
        subject_id = list(subject_groups.keys())[0] if subject_groups else None
    
    if not subject_id or subject_id not in subject_groups:
        return None, "No slices loaded"
    
    subject_info = subject_groups[subject_id]
    subject_files = subject_info['files']
    slice_idx = int(slice_idx)
    cache_key = f"{subject_id}_{len(subject_files)}_{prompt_text}_{modality}"
    
    if cache_key in processed_results_cache:
        results = processed_results_cache[cache_key]
        if 0 <= slice_idx < len(results):
            slice_info = f"Slice {slice_idx + 1}/{len(results)} ({subject_id})"
            return results[slice_idx], slice_info
    
    # If not cached, process on the fly (fallback)
    if 0 <= slice_idx < len(subject_files):
        result = process_medical_image(subject_files[slice_idx], prompt_text, modality, window_type)
        if result:
            slice_info = f"Slice {slice_idx + 1}/{len(subject_files)} ({subject_id})"
            return result, slice_info
    
    return None, f"Invalid slice index: {slice_idx}"

with gr.Blocks(css="""
    .enhanced-tab { padding: 20px; }
    .download-btn { margin-top: 10px; }
""") as demo:
    gr.Markdown("# 🏥 NeuroSAM 3: Medical Image Segmentation")
    
    demo_info = ""
    if demo_file_path:
        demo_info = f"\n\n**📁 Demo File Available:** A sample DICOM file is ready: `{demo_file_path}`\nClick 'Load Demo File' button below to use it!"
    
    gr.Markdown(f"""
    Upload a medical image (DICOM .dcm, PNG, or JPG) and type what you want to find (e.g., 'brain', 'tumor', 'skull').
    {demo_info}
    
    **Instructions:**
    1. Upload a medical image file:
       - DICOM (.dcm) files for CT or MRI scans
       - PNG/JPG files (e.g., from Kaggle datasets like brain MRI images)
    2. Enter a text prompt describing what to segment
    3. Select the imaging modality (CT or MRI)
    4. Choose the windowing strategy (for CT images)
    5. Click "Segment Structure" to process
    
    **Supported Formats:**
    - DICOM (.dcm) - Standard medical imaging format
    - PNG/JPG - Standard image formats (works with Kaggle brain MRI datasets)
    """)
    
    with gr.Tabs():
        with gr.Tab("Single Image"):
            with gr.Row():
                with gr.Column():
                    file_input = gr.File(
                        label="Upload Medical Image (DICOM .dcm, PNG, JPG)", 
                        file_types=[".dcm", ".png", ".jpg", ".jpeg"],
                        type="filepath",
                        value=demo_file_path
                    )
                    
                    load_demo_btn = gr.Button(
                        "📁 Load Demo File", 
                        variant="secondary", 
                        size="sm",
                        visible=bool(demo_file_path)
                    )
                    
                    text_input = gr.Textbox(
                        label="Text Prompt", 
                        value="brain", 
                        placeholder="e.g. brain, tumor, skull, eyes",
                        info="Describe what anatomical structure or region you want to segment"
                    )
                    
                    with gr.Row():
                        modality_dropdown = gr.Dropdown(
                            ["CT", "MRI"], 
                            label="Modality", 
                            value="MRI",
                            info="Select the imaging modality"
                        )
                        window_dropdown = gr.Dropdown(
                            ["Brain (Grey Matter)", "Bone (Skull)", "Soft Tissue (Face)"], 
                            label="Windowing Strategy (CT only)", 
                            value="Brain (Grey Matter)",
                            info="CT windowing preset (ignored for MRI)"
                        )
                    
                    submit_btn = gr.Button("Segment Structure", variant="primary", size="lg")
                    
                with gr.Column():
                    image_output = gr.Image(
                        label="Segmentation Result",
                        type="filepath"
                    )
                    
                    gr.Markdown("### Status")
                    status_text = gr.Textbox(
                        label="Processing Status",
                        value="Ready. Upload a medical image file (DICOM, PNG, or JPG) to begin.",
                        interactive=False
                    )
        
        with gr.Tab("Interactive Slice Viewer"):
            gr.Markdown("**Scroll through multiple slices/images from the same subject interactively**")
            gr.Markdown("""
            **📋 Subject Detection:** The app automatically detects subject/patient IDs from:
            - Folder names (e.g., `subject_001/`, `patient_123/`)
            - Filenames (e.g., `subject_001_slice_01.png`, `patient_123.dcm`)
            - DICOM metadata (PatientID, StudyInstanceUID)
            
            **💡 Tip:** Upload images organized by subject folders for best results!
            """)
            with gr.Row():
                with gr.Column():
                    files_input = gr.File(
                        label="Upload Multiple Images/Slices (Select multiple files)", 
                        file_types=[".dcm", ".png", ".jpg", ".jpeg"],
                        file_count="multiple",
                        type="filepath",
                        info="Upload multiple slices from the same subject (e.g., axial MRI slices). Images are automatically grouped by subject ID."
                    )
                    
                    subject_dropdown = gr.Dropdown(
                        label="Select Subject/Patient",
                        choices=[],
                        value=None,
                        interactive=True,
                        info="Select which subject's slices to view (auto-detected from filenames/folders)"
                    )
                    
                    text_input_batch = gr.Textbox(
                        label="Text Prompt", 
                        value="brain", 
                        placeholder="e.g. brain, tumor, skull, eyes",
                        info="Describe what anatomical structure or region you want to segment"
                    )
                    
                    with gr.Row():
                        modality_dropdown_batch = gr.Dropdown(
                            ["CT", "MRI"], 
                            label="Modality", 
                            value="MRI",
                            info="Select the imaging modality"
                        )
                        window_dropdown_batch = gr.Dropdown(
                            ["Brain (Grey Matter)", "Bone (Skull)", "Soft Tissue (Face)"], 
                            label="Windowing Strategy (CT only)", 
                            value="Brain (Grey Matter)",
                            info="CT windowing preset (ignored for MRI)"
                        )
                    
                    detect_subjects_btn = gr.Button("🔍 Detect Subjects", variant="secondary", size="sm")
                    submit_batch_btn = gr.Button("Process All Slices", variant="primary", size="lg")
                    
                    gr.Markdown("---")
                    gr.Markdown("### 🎛️ Slice Navigator")
                    slice_slider = gr.Slider(
                        minimum=0,
                        maximum=0,
                        step=1,
                        value=0,
                        label="Slice Number",
                        info="Use slider or arrow keys to navigate through slices",
                        interactive=False
                    )
                    
                    with gr.Row():
                        prev_btn = gr.Button("⬆️ Previous Slice", size="sm")
                        next_btn = gr.Button("⬇️ Next Slice", size="sm")
                        auto_play_btn = gr.Button("▶️ Auto-play", size="sm")
                    
                with gr.Column():
                    current_slice_output = gr.Image(
                        label="Current Slice Segmentation",
                        type="filepath",
                        height=600
                    )
                    
                    gr.Markdown("### Slice Info")
                    slice_info_text = gr.Textbox(
                        label="Current Slice",
                        value="No slices loaded",
                        interactive=False
                    )
                    
                    subject_info_text = gr.Textbox(
                        label="Subject Info",
                        value="",
                        interactive=False,
                        visible=False
                    )
                    
                    gr.Markdown("### Status")
                    status_batch_text = gr.Textbox(
                        label="Processing Status",
                        value="Ready. Upload multiple medical image files to process a sequence.",
                        interactive=False,
                        lines=4
                    )
        
        with gr.Tab("Gallery View"):
            gr.Markdown("**View all segmentations in a gallery grid**")
            with gr.Row():
                with gr.Column():
                    files_input_gallery = gr.File(
                        label="Upload Multiple Images (Select multiple files)", 
                        file_types=[".dcm", ".png", ".jpg", ".jpeg"],
                        file_count="multiple",
                        type="filepath"
                    )
                    
                    text_input_gallery = gr.Textbox(
                        label="Text Prompt", 
                        value="brain", 
                        placeholder="e.g. brain, tumor, skull, eyes"
                    )
                    
                    with gr.Row():
                        modality_dropdown_gallery = gr.Dropdown(
                            ["CT", "MRI"], 
                            label="Modality", 
                            value="MRI"
                        )
                        window_dropdown_gallery = gr.Dropdown(
                            ["Brain (Grey Matter)", "Bone (Skull)", "Soft Tissue (Face)"], 
                            label="Windowing Strategy (CT only)", 
                            value="Brain (Grey Matter)"
                        )
                    
                    submit_gallery_btn = gr.Button("Process & Show Gallery", variant="primary", size="lg")
                    
                with gr.Column():
                    gallery_output = gr.Gallery(
                        label="Segmentation Gallery",
                        show_label=True,
                        elem_id="gallery",
                        columns=2,
                        rows=2,
                        height="auto"
                    )
                    
                    status_gallery_text = gr.Textbox(
                        label="Status",
                        value="Ready. Upload multiple images to view in gallery.",
                        interactive=False
                    )
        
        with gr.Tab("Compare with Ground Truth"):
            gr.Markdown("**Compare SAM 3 segmentation with ground truth masks (e.g., from BraTS, Kaggle datasets)**")
            with gr.Row():
                with gr.Column():
                    file_input_gt = gr.File(
                        label="Upload Medical Image (DICOM .dcm, PNG, JPG)", 
                        file_types=[".dcm", ".png", ".jpg", ".jpeg"],
                        type="filepath"
                    )
                    
                    gt_mask_input = gr.File(
                        label="Upload Ground Truth Mask (PNG, JPG)", 
                        file_types=[".png", ".jpg", ".jpeg"],
                        type="filepath",
                        info="Upload the ground truth segmentation mask (binary or labeled image)"
                    )
                    
                    text_input_gt = gr.Textbox(
                        label="Text Prompt", 
                        value="brain", 
                        placeholder="e.g. brain, tumor, skull",
                        info="Describe what anatomical structure or region you want to segment"
                    )
                    
                    with gr.Row():
                        modality_dropdown_gt = gr.Dropdown(
                            ["CT", "MRI"], 
                            label="Modality", 
                            value="MRI",
                            info="Select the imaging modality"
                        )
                        window_dropdown_gt = gr.Dropdown(
                            ["Brain (Grey Matter)", "Bone (Skull)", "Soft Tissue (Face)"], 
                            label="Windowing Strategy (CT only)", 
                            value="Brain (Grey Matter)",
                            info="CT windowing preset (ignored for MRI)"
                        )
                    
                    submit_gt_btn = gr.Button("Compare Segmentation", variant="primary", size="lg")
                    
                with gr.Column():
                    image_output_gt = gr.Image(
                        label="SAM 3 Segmentation",
                        type="filepath"
                    )
                    
                    comparison_output = gr.Image(
                        label="Comparison: SAM 3 vs Ground Truth",
                        type="filepath"
                    )
                    
                    gr.Markdown("### Metrics")
                    dice_score_text = gr.Textbox(
                        label="Dice Score",
                        value="--",
                        interactive=False
                    )
                    
                    iou_score_text = gr.Textbox(
                        label="IoU Score",
                        value="--",
                        interactive=False
                    )
                    
                    gr.Markdown("### Status")
                    status_gt_text = gr.Textbox(
                        label="Processing Status",
                        value="Ready. Upload image and ground truth mask to compare.",
                        interactive=False,
                        lines=3
                    )
        
        # NEW ENHANCED TABS
        with gr.Tab("✨ Enhanced Single Image"):
            gr.Markdown("**Enhanced version with image adjustments, visualization options, and progress tracking**")
            with gr.Row():
                with gr.Column():
                    file_input_enh = gr.File(
                        label="Upload Medical Image (DICOM .dcm, PNG, JPG)", 
                        file_types=[".dcm", ".png", ".jpg", ".jpeg"],
                        type="filepath",
                        value=demo_file_path
                    )
                    
                    text_input_enh = gr.Textbox(
                        label="Text Prompt", 
                        value="brain", 
                        placeholder="e.g. brain, tumor, skull, eyes",
                        info="Describe what anatomical structure or region you want to segment"
                    )
                    
                    with gr.Row():
                        modality_enh = gr.Dropdown(
                            ["CT", "MRI"], 
                            label="Modality", 
                            value="MRI",
                            info="Select the imaging modality"
                        )
                        window_enh = gr.Dropdown(
                            ["Brain (Grey Matter)", "Bone (Skull)", "Soft Tissue (Face)"], 
                            label="Windowing Strategy (CT only)", 
                            value="Brain (Grey Matter)",
                            info="CT windowing preset (ignored for MRI)"
                        )
                    
                    # NEW: Image adjustment controls
                    gr.Markdown("### 🎨 Image Adjustments")
                    brightness_slider = gr.Slider(
                        0.5, 2.0, value=1.0, step=0.1,
                        label="Brightness",
                        info="Adjust image brightness (0.5 = darker, 2.0 = brighter)"
                    )
                    contrast_slider = gr.Slider(
                        0.5, 2.0, value=1.0, step=0.1,
                        label="Contrast",
                        info="Adjust image contrast (0.5 = lower contrast, 2.0 = higher contrast)"
                    )
                    
                    # NEW: Visualization options
                    gr.Markdown("### 🎭 Visualization Options")
                    colormap_dropdown = gr.Dropdown(
                        ["spring", "cool", "hot", "viridis", "plasma", "jet", "rainbow"],
                        label="Mask Colormap",
                        value="spring",
                        info="Color scheme for segmentation overlay"
                    )
                    transparency_slider = gr.Slider(
                        0.0, 1.0, value=0.5, step=0.1,
                        label="Mask Transparency",
                        info="Transparency of segmentation overlay (0.0 = opaque, 1.0 = transparent)"
                    )
                    
                    submit_enh_btn = gr.Button("Segment with Progress", variant="primary", size="lg")
                    
                with gr.Column():
                    # Progress indicator
                    progress_text = gr.Textbox(
                        label="Progress",
                        value="Ready. Upload a medical image file to begin.",
                        interactive=False
                    )
                    
                    image_output_enh = gr.Image(
                        label="Segmentation Result",
                        type="filepath"
                    )
                    
                    # NEW: Download button
                    download_output = gr.File(
                        label="Download Result",
                        visible=True
                    )
                    
                    # NEW: Metrics display
                    gr.Markdown("### 📊 Metrics")
                    metrics_text = gr.Textbox(
                        label="Segmentation Info",
                        value="",
                        lines=3,
                        interactive=False
                    )
        
        with gr.Tab("✨ Enhanced Batch Processing"):
            gr.Markdown("**Enhanced batch processing with ZIP download and progress tracking**")
            with gr.Row():
                with gr.Column():
                    files_input_enh_batch = gr.File(
                        label="Upload Multiple Images (Select multiple files)", 
                        file_types=[".dcm", ".png", ".jpg", ".jpeg"],
                        file_count="multiple",
                        type="filepath",
                        info="Upload multiple images to process in batch"
                    )
                    
                    text_input_enh_batch = gr.Textbox(
                        label="Text Prompt", 
                        value="brain", 
                        placeholder="e.g. brain, tumor, skull, eyes"
                    )
                    
                    with gr.Row():
                        modality_enh_batch = gr.Dropdown(
                            ["CT", "MRI"], 
                            label="Modality", 
                            value="MRI"
                        )
                        window_enh_batch = gr.Dropdown(
                            ["Brain (Grey Matter)", "Bone (Skull)", "Soft Tissue (Face)"], 
                            label="Windowing Strategy (CT only)", 
                            value="Brain (Grey Matter)"
                        )
                    
                    # Image adjustments
                    gr.Markdown("### 🎨 Image Adjustments")
                    brightness_slider_batch = gr.Slider(
                        0.5, 2.0, value=1.0, step=0.1,
                        label="Brightness"
                    )
                    contrast_slider_batch = gr.Slider(
                        0.5, 2.0, value=1.0, step=0.1,
                        label="Contrast"
                    )
                    
                    # Visualization options
                    gr.Markdown("### 🎭 Visualization Options")
                    colormap_dropdown_batch = gr.Dropdown(
                        ["spring", "cool", "hot", "viridis", "plasma", "jet", "rainbow"],
                        label="Mask Colormap",
                        value="spring"
                    )
                    transparency_slider_batch = gr.Slider(
                        0.0, 1.0, value=0.5, step=0.1,
                        label="Mask Transparency"
                    )
                    
                    submit_enh_batch_btn = gr.Button("Process Batch with Progress", variant="primary", size="lg")
                    
                with gr.Column():
                    gallery_output_enh = gr.Gallery(
                        label="Segmentation Gallery",
                        show_label=True,
                        elem_id="gallery",
                        columns=2,
                        rows=2,
                        height="auto"
                    )
                    
                    # Batch download ZIP
                    batch_download_output = gr.File(
                        label="Download All Results (ZIP)",
                        visible=True
                    )
                    
                    status_enh_batch_text = gr.Textbox(
                        label="Status",
                        value="Ready. Upload multiple images to process in batch.",
                        interactive=False,
                        lines=4
                    )

    # Single image processing
    load_demo_btn.click(
        fn=load_demo_file,
        inputs=[],
        outputs=[file_input, status_text]
    )
    
    submit_btn.click(
        fn=process_with_status,
        inputs=[file_input, text_input, modality_dropdown, window_dropdown],
        outputs=[image_output, status_text]
    )
    
    # Detect subjects when files are uploaded
    detect_subjects_btn.click(
        fn=detect_subjects,
        inputs=[files_input],
        outputs=[subject_dropdown, status_batch_text]
    )
    
    # Interactive slice viewer
    submit_batch_btn.click(
        fn=process_slices_for_viewer,
        inputs=[files_input, subject_dropdown, text_input_batch, modality_dropdown_batch, window_dropdown_batch],
        outputs=[current_slice_output, slice_slider, status_batch_text, slice_info_text, subject_dropdown, subject_info_text]
    ).then(
        lambda max_val: gr.Slider(maximum=max_val, interactive=True),
        inputs=[slice_slider],
        outputs=[slice_slider]
    )
    
    def update_slice(slice_num, files, selected_subject, prompt, mod, window):
        result, info = navigate_slice(int(slice_num), files, selected_subject, prompt, mod, window)
        return result, info
    
    slice_slider.change(
        fn=update_slice,
        inputs=[slice_slider, files_input, subject_dropdown, text_input_batch, modality_dropdown_batch, window_dropdown_batch],
        outputs=[current_slice_output, slice_info_text]
    )
    
    def prev_slice(current, files, selected_subject, prompt, mod, window):
        new_val = max(0, current - 1)
        result, info = navigate_slice(new_val, files, selected_subject, prompt, mod, window)
        return new_val, result, info
    
    def next_slice(current, max_val, files, selected_subject, prompt, mod, window):
        new_val = min(max_val, current + 1)
        result, info = navigate_slice(new_val, files, selected_subject, prompt, mod, window)
        return new_val, result, info
    
    prev_btn.click(
        fn=prev_slice,
        inputs=[slice_slider, files_input, subject_dropdown, text_input_batch, modality_dropdown_batch, window_dropdown_batch],
        outputs=[slice_slider, current_slice_output, slice_info_text]
    )
    
    next_btn.click(
        fn=next_slice,
        inputs=[slice_slider, slice_slider, files_input, subject_dropdown, text_input_batch, modality_dropdown_batch, window_dropdown_batch],
        outputs=[slice_slider, current_slice_output, slice_info_text]
    )
    
    # Gallery view
    submit_gallery_btn.click(
        fn=process_sequence,
        inputs=[files_input_gallery, text_input_gallery, modality_dropdown_gallery, window_dropdown_gallery],
        outputs=[gallery_output, status_gallery_text]
    )
    
    # Ground truth comparison
    submit_gt_btn.click(
        fn=process_with_ground_truth,
        inputs=[file_input_gt, gt_mask_input, text_input_gt, modality_dropdown_gt, window_dropdown_gt],
        outputs=[image_output_gt, comparison_output, dice_score_text, iou_score_text, status_gt_text]
    )
    
    # Enhanced single image processing
    def process_enhanced_wrapper(image_file, prompt_text, modality, window_type,
                                  brightness, contrast, colormap, transparency, progress=gr.Progress()):
        """Wrapper to return both image and download file."""
        result, status, metrics = process_with_progress(
            image_file, prompt_text, modality, window_type,
            brightness, contrast, colormap, transparency, progress
        )
        download_file = result if result else None
        return result, status, metrics, download_file
    
    submit_enh_btn.click(
        fn=process_enhanced_wrapper,
        inputs=[
            file_input_enh, text_input_enh, modality_enh, window_enh,
            brightness_slider, contrast_slider, colormap_dropdown, transparency_slider
        ],
        outputs=[image_output_enh, progress_text, metrics_text, download_output]
    )
    
    # Enhanced batch processing
    submit_enh_batch_btn.click(
        fn=process_batch_enhanced,
        inputs=[
            files_input_enh_batch, text_input_enh_batch, modality_enh_batch, window_enh_batch,
            brightness_slider_batch, contrast_slider_batch, colormap_dropdown_batch, transparency_slider_batch
        ],
        outputs=[gallery_output_enh, batch_download_output, status_enh_batch_text]
    )

if __name__ == "__main__":
    demo.launch()
