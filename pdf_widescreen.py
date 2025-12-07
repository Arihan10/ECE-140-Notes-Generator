"""
PDF Widescreen Converter with AI Infographics
For each page: transcribes with LLM, generates infographic with t+i to i generative model,
then stitches the original page with the AI-generated infographic.
Processes 5 pages in parallel for faster throughput.
"""

import argparse
import io
import os
import time
import fitz  # PyMuPDF
from google import genai
from PIL import Image
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Load environment variables from .env file
load_dotenv()

# Thread-local storage for Gemini clients
thread_local = threading.local()

# Global start time for logging
script_start_time = None

def elapsed():
    """Get formatted elapsed time since script start."""
    return f"{time.time() - script_start_time:.1f}s"

def get_client():
    """Get or create a Gemini client for the current thread."""
    if not hasattr(thread_local, 'client'):
        thread_local.client = genai.Client()
    return thread_local.client


def page_to_image(doc, page_num, rotation=0):
    """Convert a PDF page to a PIL Image."""
    page = doc[page_num]
    # Render at 2x resolution for better quality
    mat = fitz.Matrix(2, 2)
    if rotation:
        mat = mat.prerotate(rotation)
    pix = page.get_pixmap(matrix=mat)
    img_data = pix.tobytes("png")
    return Image.open(io.BytesIO(img_data))


def transcribe_with_gemini(client, image: Image.Image) -> str:
    """Send image to LLM for transcription."""
    prompt = (
        "transcribe all text and describe all diagrams (full graphic/circuit descriptions - make sure to capture all the details) in this image"
    )
    
    response = client.models.generate_content(
        model="gemini-3-pro-preview",
        contents=[prompt, image],
    )
    return response.text


def generate_infographic(client, image: Image.Image, transcription: str, target_height: int) -> Image.Image:
    """Generate an infographic using a t+i to i generative model."""
    # Calculate 9:16 dimensions
    target_width = int(target_height * (9 / 16))
    
    prompt = f"""convert this to a well designed, modern infographic. make sure to read and get all the text right, and keep the diagrams the exact same (and create them correctly)! lastly, make sure the infographic is beautiful, well designed, and easy to read and follow.

the infographic should be {target_width}x{target_height} pixels (9:16 aspect ratio).

here is a transcription of the image for help in getting the content of the text/diagrams right:

{transcription}"""

    response = client.models.generate_content(
        model="gemini-3-pro-image-preview",
        contents=[prompt, image],
    )
    
    # Extract the generated image from response
    for part in response.parts:
        if part.inline_data is not None:
            # Convert inline_data bytes to PIL Image
            image_bytes = part.inline_data.data
            generated_image = Image.open(io.BytesIO(image_bytes))
            # Resize to exact target dimensions
            return generated_image.resize((target_width, target_height), Image.Resampling.LANCZOS)
    
    # Fallback: return a white image if generation fails
    print(f"  Warning: Image generation failed, using white placeholder")
    return Image.new('RGB', (target_width, target_height), 'white')


def process_single_page(page_data: tuple) -> tuple:
    """
    Process a single page: transcribe, generate infographic, stitch, save.
    Returns (page_num, output_path).
    """
    page_num, page_image, pages_to_process, pages_dir = page_data
    
    client = get_client()
    page_width, page_height = page_image.size
    
    print(f"[{elapsed()}] [Page {page_num + 1}/{pages_to_process}] Transcribing...")
    transcription = transcribe_with_gemini(client, page_image)
    print(f"[{elapsed()}] [Page {page_num + 1}/{pages_to_process}] Transcription complete ({len(transcription)} chars)")
    
    print(f"[{elapsed()}] [Page {page_num + 1}/{pages_to_process}] Generating infographic...")
    infographic = generate_infographic(client, page_image, transcription, page_height)
    print(f"[{elapsed()}] [Page {page_num + 1}/{pages_to_process}] Infographic complete")
    
    # Stitch images together
    infographic_width, _ = infographic.size
    total_width = page_width + infographic_width
    
    combined = Image.new('RGB', (total_width, page_height), 'white')
    combined.paste(page_image, (0, 0))
    combined.paste(infographic, (page_width, 0))
    
    # Save immediately to pages directory
    output_path = os.path.join(pages_dir, f"page_{page_num:04d}.png")
    combined.save(output_path)
    
    print(f"[{elapsed()}] [Page {page_num + 1}/{pages_to_process}] Saved: {output_path}")
    
    return (page_num, output_path)


def convert_pdf_to_widescreen(input_path: str, output_path: str = None, num_pages: int = None, max_workers: int = 5, resume: bool = False):
    """
    For each page in the PDF:
    1. Transcribe with LLM
    2. Generate infographic with t+i to i generative model
    3. Stitch original page with generated infographic
    
    Processes pages in parallel batches of max_workers (default 5).
    Saves intermediate images to /pages directory.
    """
    global script_start_time
    script_start_time = time.time()
    
    if output_path is None:
        output_path = input_path.rsplit('.', 1)[0] + '_wide.pdf'
    
    # Create pages directory next to input file
    input_dir = os.path.dirname(os.path.abspath(input_path))
    pages_dir = os.path.join(input_dir, "pages")
    os.makedirs(pages_dir, exist_ok=True)
    
    # Open the input PDF
    src_doc = fitz.open(input_path)
    
    # Determine how many pages to process
    total_pages = len(src_doc)
    pages_to_process = min(num_pages, total_pages) if num_pages else total_pages
    
    # Check which pages already exist if resume mode
    existing_pages = set()
    if resume:
        for filename in os.listdir(pages_dir):
            if filename.startswith("page_") and filename.endswith(".png"):
                try:
                    page_num = int(filename[5:9])
                    if page_num < pages_to_process:
                        existing_pages.add(page_num)
                except ValueError:
                    pass
        if existing_pages:
            print(f"[{elapsed()}] Resume mode: found {len(existing_pages)} existing pages, skipping them\n")
    
    print(f"[{elapsed()}] Processing {pages_to_process} pages with {max_workers} parallel workers...")
    print(f"[{elapsed()}] Saving intermediate images to: {pages_dir}\n")
    
    # Pre-convert pages to images (only those we need to process)
    page_images = []
    for page_num in range(pages_to_process):
        if page_num in existing_pages:
            print(f"[{elapsed()}] Skipping page {page_num + 1}/{pages_to_process} (already exists)")
            continue
            
        src_page = src_doc[page_num]
        src_rect = src_page.rect
        
        # Check if page is landscape (rotated sideways)
        is_landscape = src_rect.width > src_rect.height
        rotation = -90 if is_landscape else 0  # Clockwise rotation to portrait
        
        page_image = page_to_image(src_doc, page_num, rotation)
        page_images.append((page_num, page_image, pages_to_process, pages_dir))
        
        status = " (rotated)" if is_landscape else ""
        print(f"[{elapsed()}] Converted page {page_num + 1}/{pages_to_process} to image{status}")
    
    src_doc.close()
    
    if not page_images:
        print(f"\n[{elapsed()}] All pages already exist, skipping to PDF compilation...")
    else:
        print(f"\n[{elapsed()}] Starting parallel processing of {len(page_images)} pages...\n")
        
        # Process pages in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_page = {
                executor.submit(process_single_page, page_data): page_data[0]
                for page_data in page_images
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_page):
                page_num = future_to_page[future]
                try:
                    future.result()
                except Exception as e:
                    print(f"[{elapsed()}] [Page {page_num + 1}] Error: {e}")
                    # Create a placeholder on error
                    page_image = [p[1] for p in page_images if p[0] == page_num][0]
                    page_width, page_height = page_image.size
                    target_width = int(page_height * (9 / 16))
                    combined = Image.new('RGB', (page_width + target_width, page_height), 'white')
                    combined.paste(page_image, (0, 0))
                    error_path = os.path.join(pages_dir, f"page_{page_num:04d}.png")
                    combined.save(error_path)
                    print(f"[{elapsed()}] [Page {page_num + 1}] Saved placeholder: {error_path}")
    
    # Load all images from pages directory and compile into PDF
    print(f"\n[{elapsed()}] Compiling PDF from {pages_to_process} pages...")
    processed_images = []
    for page_num in range(pages_to_process):
        img_path = os.path.join(pages_dir, f"page_{page_num:04d}.png")
        if os.path.exists(img_path):
            processed_images.append(Image.open(img_path))
        else:
            print(f"[{elapsed()}] Warning: Missing page {page_num + 1}, skipping")
    
    # Save all processed images as a new PDF
    print(f"[{elapsed()}] Saving output PDF...")
    if processed_images:
        processed_images[0].save(
            output_path,
            "PDF",
            save_all=True,
            append_images=processed_images[1:] if len(processed_images) > 1 else [],
            resolution=150
        )
    
    print(f"[{elapsed()}] Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="PDF Widescreen Converter with AI Infographics",
        epilog="Requires GOOGLE_API_KEY in .env file or environment variable."
    )
    parser.add_argument("input", help="Input PDF file")
    parser.add_argument("-o", "--output", help="Output PDF file (default: input_wide.pdf)")
    parser.add_argument("-n", "--num-pages", type=int, help="Number of pages to process (default: all)")
    parser.add_argument("-w", "--workers", type=int, default=5, help="Number of parallel workers (default: 5)")
    parser.add_argument("-r", "--resume", action="store_true", help="Skip pages that already exist in /pages directory")
    
    args = parser.parse_args()
    
    convert_pdf_to_widescreen(args.input, args.output, args.num_pages, args.workers, args.resume)


if __name__ == "__main__":
    main()
