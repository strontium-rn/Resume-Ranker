# AI-Powered Resume Ranking System

A backend API that automates resume screening by intelligently parsing resumes, matching them against job descriptions, and generating a ranked list of candidates.

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.103.2-009688.svg)](https://fastapi.tiangolo.com/)


## Key Features

-   **Multi-Format Ingestion**: Accepts resumes in various formats including PDF, DOCX, images (JPG, PNG), and ZIP archives.
-   **Intelligent OCR**: Uses the **Google Gemini API** to reliably extract text and structure from complex resume layouts, including multi-column designs.
-   **Hybrid Ranking Model**: Ranks candidates using a weighted score that combines:
    -   **Keyword skill matching**.
    -   **Semantic similarity** using a Sentence-BERT model (`all-MiniLM-L6-v2`) to understand context beyond keywords.
-   **Robust API**: Built with FastAPI for high performance and automatic interactive documentation.

## How It Works

1.  **Ingest**: The API receives a job description (JSON) and candidate resumes (files).
2.  **Parse**: Each resume is processed by the **Google Gemini API** to convert its content into a standardized JSON structure.
3.  **Rank**: The system calculates a match score for each resume based on skill alignment, experience, and deep semantic similarity to the job description.
4.  **Respond**: A ranked list of candidates, with their scores and a recommendation, is returned as a JSON response.

**Core Technologies**: Python, FastAPI, Google Gemini API, Sentence-Transformers, PyMuPDF.

## Quick Start

### 1. Prerequisites

-   Python 3.9+
-   Google Gemini API Key

### 2. Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/strontium-rn/Resume-Ranker.git
    cd Resume-Ranker
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set up environment variables:**
    Create a `.env` file in the root directory and add your API key:
    ```    GEMINI_API_KEY="YOUR_API_KEY_HERE"
    ```

### 3. Running the Application

1.  **Start the server:**
    ```bash
    uvicorn app:app --reload
    ```
2.  **Access the API docs:**
    Navigate to `http://127.0.0.1:8000/docs` in your browser for the interactive Swagger UI.

## API Usage

Send a `POST` request to the `/process_and_rank` endpoint with `multipart/form-data`.

-   `job_description` (JSON string): The job details.
-   `files` (File Upload): One or more resume files.

### Sample Response

```json
{
  "status": "success",
  "message": "Files processed and ranked successfully.",
  "external_rankings": [
    {
      "rank": 1,
      "filename": "Aarya CV.pdf",
      "overall_score": 0.714,
      "recommendation": "STRONG RECOMMEND",
      "details": {
        "skill_score": 1.0,
        "experience_score": 0.5,
        "semantic_similarity": 0.668
      }
    },
    {
      "rank": 2,
      "filename": "charles maclur cv.pdf",
      "overall_score": 0.574,
      "recommendation": "RECOMMEND",
      "details": {
        "skill_score": 0.75,
        "experience_score": 0.5,
        "semantic_similarity": 0.488
      }
    }
  ]
}
