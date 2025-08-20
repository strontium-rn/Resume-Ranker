import os
import logging
import json
from pathlib import Path
from typing import List, Dict, Any
from dotenv import load_dotenv

import fitz
import google.generativeai as genai
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from PIL import Image

logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
load_dotenv()
try:
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
except KeyError:
    raise Exception("GEMINI_API_KEY environment variable not set. Please create a .env file with your key.")

# --- MODEL INITIALIZATION ---
MODEL_NAME = "gemini-1.5-flash-latest"
model = genai.GenerativeModel(MODEL_NAME)

# --- THE INTELLIGENT PROMPT FOR STRUCTURED JSON ---
GEMINI_PROMPT = """
You are an expert HR data extraction assistant. Analyze the provided resume image(s) and convert the content into a structured, valid JSON object following this exact schema:
{
  "personal_details": {"name": "Full Name", "email": "email@address.com", "phone": "Phone Number", "linkedin": "LinkedIn URL/username"},
  "summary": "The professional summary or objective text.",
  "work_experience": [{"role": "Job Title", "company": "Company Name", "location": "City, State", "dates": "Start - End Date", "description": ["Responsibility 1.", "Accomplishment 2."]}],
  "education": [{"institution": "University Name", "degree": "Degree and Major", "dates": "Start - End Year", "gpa": "GPA"}],
  "skills": ["Skill 1", "Skill 2"],
  "other_sections": {"Section Title 1": ["Bullet point 1"], "Section Title 2": ["Bullet point 2"]}
}
**Rules:**
- Analyze the layout carefully to correctly associate text with its proper section.
- For sections like 'VOLUNTEER' or 'CERTIFICATIONS', place them in the `other_sections` object.
- If a section or field is not found, use an empty list [], empty object {}, or empty string "".
- The final output MUST be a single, valid JSON object inside a ```json ... ``` block. Do not include any other text.
"""


def _get_images_from_file(file_path: Path) -> List[Image.Image]:
    """Converts a PDF or image file into a list of PIL Image objects."""
    images = []
    image_extensions = ['.png', '.jpg', 'jpeg']
    if file_path.suffix.lower() in image_extensions:
        images.append(Image.open(file_path))
    elif file_path.suffix.lower() == '.pdf':
        try:
            doc = fitz.open(file_path)
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
            doc.close()
        except Exception as e:
            logger.error(f"Failed to read PDF '{file_path.name}'. Reason: {e}")
            return []
    return images


def process_cv_with_gemini(file_path: Path) -> Dict[str, Any] | None:
    """
    Processes a CV (image or PDF) using the Gemini API to extract its content
    into a structured JSON object. Returns the parsed dictionary, or None on failure.
    """
    logger.info(f"Parsing '{file_path.name}' with Gemini API for structured JSON...")
    try:
        images = _get_images_from_file(file_path)
        if not images:
            logger.warning(f"Could not extract images from: {file_path.name}")
            return None

        prompt_parts = [GEMINI_PROMPT]
        prompt_parts.extend(images)

        response = model.generate_content(
            prompt_parts,
            safety_settings={
                HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
                HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
            }
        )
        
        response_text = response.text.strip()
        # Robustly find and parse the JSON block
        json_start = response_text.find('```json')
        json_end = response_text.rfind('```')
        
        if json_start != -1 and json_end != -1:
            json_string = response_text[json_start + 7 : json_end]
            parsed_json = json.loads(json_string)
            logger.info(f"Successfully parsed structured JSON from '{file_path.name}'.")
            return parsed_json
        else:
            logger.error(f"Gemini did not return a valid JSON block for '{file_path.name}'.")
            return None

    except Exception as e:
        logger.error(f"An API error occurred while parsing '{file_path.name}'. Reason: {e}", exc_info=True)
        return None