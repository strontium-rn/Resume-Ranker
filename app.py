# --- 1. Standard Library Imports ---
import json
import logging
import shutil
import uuid
import zipfile
import fitz
from pathlib import Path
from typing import List, Optional
from fpdf import FPDF
# --- 2. Third-Party Library Imports ---
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import ValidationError
from sentence_transformers import SentenceTransformer
from tika import parser as tika_parser
# import pytesseract
# --- 3. Your Local Application Imports ---
from config.logging_config import setup_logging

from core.resume_ranker import  rank_resumes , load_ranking_model
from job_desc.job_schema import JobDescription
from job_desc.job_pdf_generator import create_jd_pdf
from job_desc.cv_pdf_generator import create_beautiful_pdf_from_json
# from processing.cv_converter import convert_cvs_to_searchable_pdfs
from gemini.gemini_processor import process_cv_with_gemini

from core.resume_ranker_aarya import run_resume_ranker
from core.resume_ranker_aarya import get_latest_upload_paths  
# --- Setup ---
setup_logging()
logger = logging.getLogger(__name__)

# --- FastAPI Application ---
app = FastAPI(title="Bulk Resume Validation and Preparation API")

MODEL_NAME = 'all-MiniLM-L6-v2'
_model_instance: Optional[SentenceTransformer] = None

def get_ranking_model() -> SentenceTransformer:
    
    global _model_instance
    if _model_instance is None:
        logger.info(f"SINGLETON: Loading Sentence Transformer model for the first time: {MODEL_NAME}")
        _model_instance = SentenceTransformer(MODEL_NAME)
        logger.info("SINGLETON: Sentence Transformer model loaded successfully.")
    return _model_instance


def is_file_readable(file_path: Path) -> bool:
    """Checks if a file is 'readable' by attempting to extract text from it."""
    logger.info(f"Validating file: {file_path.name}")
    try:
        parsed = tika_parser.from_file(str(file_path))
        if parsed and 'content' in parsed and parsed['content'] and not parsed['content'].isspace():
            logger.info(
                f"Successfully extracted text from {file_path.name}. File is valid.")
            return True
        else:
            logger.warning(
                f"Tika could not extract meaningful content from {file_path.name}.")
            return False
    except Exception as e:
        logger.error(
            f"An exception occurred while trying to read {file_path.name}: {e}")
        return False

# --- Application Lifecycle Event (Correct Singleton Pattern) ---
@app.on_event("startup")
def startup_event():
    """Load the ML model once when the application starts up."""
    app.state.ranker = load_ranking_model()
# --- API Endpoints ---
def get_ranker():
    """Dependency to provide the singleton model instance to endpoints."""
    return app.state.ranker
@app.post("/process_and_rank/")
async def process_and_rank(
    job_description_json: str = Form(..., description="A JSON string representing the structured Job Description."),
    files: list[UploadFile] = File(...),
    ranker_model: SentenceTransformer = Depends(get_ranker)
):
    """
    Receives CVs and a JD, processes ALL valid files with Gemini to get structured data,
    re-renders them as clean PDFs, ranks them, and returns the results.
    """
    try:
        job_description_object = JobDescription.parse_raw(job_description_json)
    except (ValidationError, json.JSONDecodeError) as e:
        raise HTTPException(status_code=422, detail=f"Invalid Job Description format: {e}")

    # --- SIMPLIFIED DIRECTORY STRUCTURE ---
   
    request_id = str(uuid.uuid4())
    request_temp_dir = Path("temp_uploads") / request_id
    request_temp_dir.mkdir(parents=True, exist_ok=True)
    cv_staging_dir = request_temp_dir / "staged_cvs"
    cv_staging_dir.mkdir(exist_ok=True)
   
    staged_file_paths = []
    corrupted_files = []

    try:
        # --- STAGE 1: STAGE ALL UPLOADED FILES DIRECTLY ---
        for uploaded_file in files:
            # Case 1: The file is a ZIP archive
            if uploaded_file.content_type in ["application/zip", "application/x-zip-compressed"]:
                logger.info(f"Extracting and flattening ZIP file: {uploaded_file.filename}")
                temp_zip_path = request_temp_dir / uploaded_file.filename
                with temp_zip_path.open("wb") as buffer:
                    shutil.copyfileobj(uploaded_file.file, buffer)

                with zipfile.ZipFile(temp_zip_path, 'r') as zf:
                    for member in zf.infolist():
                        if member.is_dir() or member.filename.startswith('__MACOSX'):
                            continue
                        
                        original_filename = Path(member.filename).name
                        if not original_filename:
                            continue

                        # Save the extracted file directly to the main request temp directory
                        final_cv_path = cv_staging_dir  / original_filename
                        staged_file_paths.append(final_cv_path)

                        with zf.open(member) as source, open(final_cv_path, "wb") as target:
                            shutil.copyfileobj(source, target)
                temp_zip_path.unlink()
            
            # Case 2: The file is a single CV
            else:
                # Save the single file directly to the main request temp directory
                final_cv_path = cv_staging_dir / uploaded_file.filename
                with final_cv_path.open("wb") as buffer:
                    shutil.copyfileobj(uploaded_file.file, buffer)
                staged_file_paths.append(final_cv_path)
        
        if not staged_file_paths:
            raise HTTPException(status_code=400, detail="No files found to process.")

        # --- STAGE 2: PROCESS ALL FILES WITH GEMINI AND REPLACE THEM ---
        logger.info(f"Processing {len(staged_file_paths)} files with Gemini API...")
        processed_cv_jsons = []
        final_paths_for_ranking = []

        
        for file_path in staged_file_paths:

            cv_json = process_cv_with_gemini(file_path)

            if cv_json:
                cv_json['original_filename'] = file_path.name
                processed_cv_jsons.append(cv_json)
                file_stem = file_path.stem
                final_pdf_path = file_path.parent / f"{file_stem}.pdf"
                
                if create_beautiful_pdf_from_json(cv_json, str(final_pdf_path)):
                    final_paths_for_ranking.append(file_path)
                else:
                    logger.warning(f"Failed to render beautiful PDF for {file_path.name}. Excluding.")
                    corrupted_files.append(file_path.name)
            else:
                logger.warning(f"Gemini failed to parse {file_path.name}. Excluding.")
                corrupted_files.append(file_path.name)

        if not processed_cv_jsons:
            raise HTTPException(status_code=500, detail="Gemini failed to process any of the provided CVs.")
        
        # --- STAGE 3: RANKING ---
    
        temp_jd_path = request_temp_dir / "job_description.pdf"
        create_jd_pdf(job_description_object, temp_jd_path)
        
       
        jd_json_dict = job_description_object.dict()


        
        # --- resume_ranker.py integration ---
        try:
            # grab latest uploaded paths
            job_file_path, resume_file_paths = get_latest_upload_paths("temp_uploads")

            # run the ranking system
            external_rankings = run_resume_ranker(
                job_file_path=job_file_path,
                resume_file_paths=resume_file_paths
            )
        except Exception as e:
            logger.error(f"Resume ranker integration failed: {e}")
            external_rankings = []

        
        return {
            "status": "success",
            "message": "Files processed and ranked successfully.",
            "successfully_processed_cvs": [p.name for p in final_paths_for_ranking],
            "failed_to_process": list(set(corrupted_files)),
            "external_rankings": external_rankings # from resume_ranker.py
        }

    except Exception as e:
        if not isinstance(e, HTTPException):
            logger.error(f"An unexpected error occurred: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail="An unexpected server error occurred.")
        raise e
    finally:
        if request_temp_dir.exists():
            # shutil.rmtree(request_temp_dir)
            logger.info(f"Cleaned up temporary request directory: {request_temp_dir}")

        


@app.get("/")
def read_root():
    return {"message": "API is running. Use the /docs endpoint for details."}

#start the server
if __name__ == "__main__":
    import uvicorn
    
    # Start the FastAPI server
    uvicorn.run(
        "app:app",  # app:app means the 'app' object from the 'app' module
        host="0.0.0.0",  # Allow connections from any IP
        port=8000,       # Port to run on
        reload=True      # Auto-reload when code changes
    )
