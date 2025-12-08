import os
import tempfile
import gradio as gr
import torch
import pydicom
import numpy as np
from PIL import Image
from transformers import Sam3Processor, Sam3Model
import matplotlib.pyplot as plt

def process_medical_image(dicom_file, prompt_text, modality, window_type, model, processor, device):
    """
    Process a DICOM medical image and perform segmentation using SAM 3.

    Args:
        dicom_file: Path to DICOM file (from Gradio File component)
        prompt_text: Text prompt describing what to segment
        modality: "CT" or "MRI"
        window_type: Windowing strategy for CT images
        model: The loaded SAM 3 model
        processor: The loaded SAM 3 processor
        device: The device (cpu/cuda) the model is on

    Returns:
        Path to output image with segmentation overlay, or None on error
    """
    # Check if model is loaded
    if model is None or processor is None:
        print("❌ Error: Model not loaded. Please check the model loading section.")
        return None

    # Validate inputs
    if dicom_file is None:
        return None

    if not prompt_text or not prompt_text.strip():
        print("⚠️ Warning: Empty prompt text. Using default 'brain'.")
        prompt_text = "brain"

    try:
        # --- A. Read DICOM ---
        # Gradio File component returns a file path string
        dicom_path = dicom_file if isinstance(dicom_file, str) else str(dicom_file)

        if not os.path.exists(dicom_path):
            print(f"❌ Error: DICOM file not found at {dicom_path}")
            return None

        ds = pydicom.dcmread(dicom_path)

        # Check if pixel data exists
        if not hasattr(ds, 'pixel_array'):
            print("❌ Error: DICOM file does not contain pixel data.")
            return None

        raw = ds.pixel_array.astype(np.float32)
        slope = getattr(ds, 'RescaleSlope', 1)
        intercept = getattr(ds, 'RescaleIntercept', 0)
        img_hu = raw * slope + intercept

        # --- B. Apply Windowing ---
        if modality == "CT":
            if window_type == "Brain (Grey Matter)":
                level, width = 40, 80
            elif window_type == "Bone (Skull)":
                level, width = 500, 2000
            else:  # Soft Tissue / Face
                level, width = 40, 400
            img_min = level - (width / 2)
            img_max = level + (width / 2)
        else:  # MRI (Percentile based)
            img_min = np.percentile(img_hu, 1)
            img_max = np.percentile(img_hu, 99)

        # Handle division by zero
        img_range = img_max - img_min
        if img_range <= 0:
            print("⚠️ Warning: Invalid image range. Using full range.")
            img_min = np.min(img_hu)
            img_max = np.max(img_hu)
            img_range = img_max - img_min
            if img_range <= 0:
                print("❌ Error: Cannot process image with zero range.")
                return None

        img_windowed = (img_hu - img_min) / img_range
        img_windowed = np.clip(img_windowed, 0, 1)

        # Convert to RGB for SAM 3
        img_uint8 = (img_windowed * 255).astype(np.uint8)

        # Handle grayscale to RGB conversion
        if len(img_uint8.shape) == 2:
            pil_image = Image.fromarray(img_uint8).convert('RGB')
        else:
            pil_image = Image.fromarray(img_uint8)

        # --- C. Run SAM 3 Inference ---
        try:
            inputs = processor(images=pil_image, text=prompt_text, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            results = processor.post_process_instance_segmentation(
                outputs, threshold=0.4, target_sizes=[pil_image.size[::-1]]
            )[0]
        except Exception as e:
            print(f"❌ Error during model inference: {e}")
            return None

        # --- D. Draw Masks on Image ---
        # Create a figure to plot the result
        plt.figure(figsize=(10, 10))
        plt.imshow(pil_image)

        # Check if masks exist in results
        if 'masks' in results and results['masks'] is not None:
            masks = results['masks'].cpu().numpy()
            if len(masks) > 0:
                final_mask = np.any(masks, axis=0)
                plt.imshow(final_mask, alpha=0.5, cmap='spring')  # Overlay mask
            else:
                print("⚠️ Warning: No masks found in segmentation results.")
        else:
            print("⚠️ Warning: No masks in results. Showing original image.")

        plt.axis('off')
        plt.title(f"Segmentation: {prompt_text}", fontsize=12, pad=10)

        # Save plot to a temporary file with unique name
        output_file = tempfile.NamedTemporaryFile(delete=False, suffix='.png')
        output_path = output_file.name
        output_file.close()

        plt.savefig(output_path, bbox_inches='tight', pad_inches=0, dpi=100)
        plt.close()

        return output_path

    except pydicom.errors.InvalidDicomError as e:
        print(f"❌ Error: Invalid DICOM file format. {e}")
        return None
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        import traceback
        traceback.print_exc()
        return None

def create_gradio_interface(model_instance, processor_instance, device_instance, demo_file_path=None):
    demo_file_available = False
    if demo_file_path and os.path.exists(demo_file_path):
        demo_file_available = True

    with gr.Blocks(theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🏥 NeuroSAM 3: Medical Image Segmentation")

        demo_info = ""
        if demo_file_available and demo_file_path:
            demo_info = f"\n\n**📁 Demo File Available:** A sample DICOM file is ready: `{demo_file_path}`\nClick 'Load Demo File' button below to use it!"

        gr.Markdown(f"""
        Upload a DICOM file (CT or MRI) and type what you want to find (e.g., 'brain', 'skull', 'eyes').
        {demo_info}

        **Instructions:**
        1. Upload a DICOM (.dcm) file (or click 'Load Demo File' if available)
        2. Enter a text prompt describing what to segment
        3. Select the imaging modality (CT or MRI)
        4. Choose the windowing strategy (for CT images)
        5. Click "Segment Structure" to process

        **Note:** Make sure GPU is enabled in Colab (Runtime → Change runtime type → GPU) for best performance.

        **Public Datasets:**
        - UniqueData/dicom-brain-dataset (Hugging Face) - MRI Brain scans
        - The Cancer Imaging Archive (TCIA) - Various medical imaging
        - Imaging Data Commons (IDC) - Large collection of DICOM files
        """)

        with gr.Row():
            with gr.Column():
                file_input = gr.File(
                    label="Upload DICOM (.dcm)",
                    file_types=[".dcm"],
                    type="filepath",
                    value=demo_file_path if demo_file_available else None
                )

                load_demo_btn = gr.Button(
                    "📁 Load Demo File",
                    variant="secondary",
                    size="sm",
                    visible=demo_file_available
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
                    value="Ready. Upload a DICOM file to begin.",
                    interactive=False
                )

        def load_demo_file_fn():
            """Load the demo DICOM file."""
            if demo_file_available and demo_file_path and os.path.exists(demo_file_path):
                return demo_file_path, f"✅ Demo file loaded: {demo_file_path}\nReady to segment!"
            else:
                return None, "⚠️ Demo file not found. Please upload a DICOM file."

        def process_with_status_fn(dicom_file, prompt_text, modality, window_type):
            """Wrapper function to update status during processing."""
            if model_instance is None or processor_instance is None:
                return None, "❌ Error: Model not loaded. Please check the model loading section above."

            if dicom_file is None:
                return None, "⚠️ Please upload a DICOM file or load the demo file."

            result = process_medical_image(dicom_file, prompt_text, modality, window_type, model_instance, processor_instance, device_instance)

            if result is None:
                return None, "❌ Processing failed. Check console for error details."
            else:
                return result, "✅ Segmentation complete!"

        load_demo_btn.click(
            fn=load_demo_file_fn,
            inputs=[],
            outputs=[file_input, status_text]
        )

        submit_btn.click(
            fn=process_with_status_fn,
            inputs=[file_input, text_input, modality_dropdown, window_dropdown],
            outputs=[image_output, status_text]
        )
    return demo
