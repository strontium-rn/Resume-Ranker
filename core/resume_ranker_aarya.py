import re
import json
import os
from typing import List, Dict, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Mock classes for when packages aren't installed
try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
except:
    print("Warning: spaCy not available. Name extraction will be limited.")
    nlp = None

try:
    from sentence_transformers import SentenceTransformer
    sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
except:
    print("Warning: sentence-transformers not available. Using fallback similarity.")
    sbert_model = None

try:
    from fuzzywuzzy import fuzz
except:
    print("Warning: fuzzywuzzy not available. Using fallback fuzzy matching.")
    class MockFuzz:
        @staticmethod
        def ratio(a, b):
            return 80 if a.lower() in b.lower() or b.lower() in a.lower() else 0
    fuzz = MockFuzz()

try:
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
except:
    print("Warning: scikit-learn/numpy not available. Using fallback similarity.")
    def cosine_similarity(a, b):
        return [[0.5]]
    import math
    class MockNumPy:
        @staticmethod
        def mean(x):
            return sum(x) / len(x) if x else 0
        @staticmethod
        def std(x):
            if not x:
                return 0
            mean_val = sum(x) / len(x)
            return math.sqrt(sum((val - mean_val) ** 2 for val in x) / len(x))
        @staticmethod
        def max(x):
            return max(x) if x else 0
    np = MockNumPy()

try:
    import PyPDF2
except:
    print("Warning: PyPDF2 not available. PDF extraction disabled.")
    PyPDF2 = None

@dataclass
class Contact:
    """Contact information data structure"""
    email: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    website: Optional[str] = None

@dataclass
class Education:
    """Education information data structure"""
    degree: Optional[str] = None
    institution: Optional[str] = None
    field_of_study: Optional[str] = None
    graduation_year: Optional[str] = None
    gpa: Optional[str] = None

@dataclass
class Experience:
    """Work experience data structure"""
    job_title: Optional[str] = None
    company: Optional[str] = None
    duration: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    description: Optional[str] = None
    responsibilities: List[str] = None

@dataclass
class JobDetails:
    """Current job seeking details"""
    preferred_role: Optional[str] = None
    expected_salary: Optional[str] = None
    location_preference: Optional[str] = None
    availability: Optional[str] = None

@dataclass
class ResumeEntity:
    """Main resume entity structure"""
    name: Optional[str] = None
    contact: Contact = None
    skills: List[str] = None
    education: List[Education] = None
    experience: List[Experience] = None
    job_details: JobDetails = None
    raw_text: Optional[str] = None

def pdf_to_text(pdf_path: str) -> str:
    """Extracts all text from a PDF file."""
    if not PyPDF2:
        return ""
    
    text = ""
    try:
        with open(pdf_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                text += page.extract_text() or ""
    except Exception as e:
        print(f"Error reading {pdf_path}: {e}")
    return text

def smart_file_loader(file_path: str) -> Union[dict, str]:
    """Smart loader that detects if file contains JSON or PDF content regardless of extension"""
    
    try:
        # First, try to read as text and parse as JSON
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            
        # Check if it looks like JSON
        if content.startswith('{') and content.endswith('}'):
            try:
                parsed_json = json.loads(content)
                print(f"  -> Successfully parsed as JSON with keys: {list(parsed_json.keys())}")
                return parsed_json
            except json.JSONDecodeError as e:
                print(f"File looks like JSON but failed to parse: {e}")
                return content  # Return as text if JSON parsing fails
        
        # If not JSON, return as text
        print(f"  -> Content is plain text, length: {len(content)} characters")
        return content
        
    except UnicodeDecodeError:
        # If UTF-8 fails, it might be a real PDF - try PDF extraction
        print(f"UTF-8 decode failed for {file_path}, trying as PDF...")
        try:
            return pdf_to_text(file_path)
        except Exception as pdf_error:
            print(f"PDF extraction also failed: {pdf_error}")
            
            # Last resort: try with different encodings
            for encoding in ['latin1', 'cp1252', 'iso-8859-1']:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        content = f.read().strip()
                        # Try to parse as JSON again
                        if content.startswith('{') and content.endswith('}'):
                            try:
                                return json.loads(content)
                            except:
                                pass
                        return content
                except:
                    continue
                    
            print(f"Could not read file {file_path} with any encoding")
            return ""

    except Exception as e:
        print(f"Unexpected error reading {file_path}: {e}")
        return ""

class FixedResumeInformationExtractor:
    """Enhanced resume information extractor with proper JSON and text handling"""
    
    def __init__(self):
        self.email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        self.phone_pattern = r'(\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
        self.linkedin_pattern = r'(?:https?://)?(?:www\.)?linkedin\.com/in/[\w-]+/?'
        self.github_pattern = r'(?:https?://)?(?:www\.)?github\.com/[\w-]+/?'
        
        # Common skill keywords
        self.skill_keywords = {
            'python': ['python', 'py', 'python3'],
            'java': ['java', 'java8', 'java11'],
            'javascript': ['javascript', 'js', 'node.js', 'nodejs'],
            'machine learning': ['machine learning', 'ml', 'artificial intelligence', 'ai'],
            'tensorflow': ['tensorflow', 'tf'],
            'pytorch': ['pytorch', 'torch'],
            'scikit-learn': ['scikit-learn', 'sklearn'],
            'pandas': ['pandas', 'pd'],
            'numpy': ['numpy', 'np'],
            'sql': ['sql', 'mysql', 'postgresql'],
            'data science': ['data science', 'data analysis'],
            'deep learning': ['deep learning', 'neural networks'],
        }

    def extract_entities(self, resume_data) -> ResumeEntity:
        """Main method to extract all entities from resume data"""
        entity = ResumeEntity()
        
        if isinstance(resume_data, str):
            # Text-based processing
            entity.raw_text = resume_data
            print("Extracting entities from text data...")
            entity.name = self._extract_name_from_text(resume_data)
            entity.contact = self._extract_contact_from_text(resume_data)
            entity.skills = self._extract_skills_from_text(resume_data)
            entity.education = self._extract_education_from_text(resume_data)
            entity.experience = self._extract_experience_from_text(resume_data)
            entity.job_details = self._extract_job_details_from_text(resume_data)
        else:
            # JSON-based processing
            entity.raw_text = self._extract_all_text(resume_data)
            print("Extracting entities from JSON data...")
            entity.name = self._extract_name_from_json(resume_data)
            entity.contact = self._extract_contact_from_json(resume_data)
            entity.skills = self._extract_skills_from_json(resume_data)
            entity.education = self._extract_education_from_json(resume_data)
            entity.experience = self._extract_experience_from_json(resume_data)
            entity.job_details = self._extract_job_details_from_json(resume_data)
        
        print(f"Name: {entity.name}")
        print(f"Contact: {entity.contact.email if entity.contact else 'None'}")
        print(f"Skills: {len(entity.skills) if entity.skills else 0} found")
        print(f"Education: {len(entity.education) if entity.education else 0} entries")
        print(f"Experience: {len(entity.experience) if entity.experience else 0} entries")
        
        return entity

    def _extract_name_from_json(self, data: dict) -> Optional[str]:
        """Extract name from JSON structure"""
        try:
            if 'personal_details' in data and 'name' in data['personal_details']:
                return data['personal_details']['name'].strip()
            if 'name' in data:
                return data['name'].strip()
        except:
            pass
        return None

    def _extract_contact_from_json(self, data: dict) -> Contact:
        """Extract contact from JSON structure"""
        contact = Contact()
        try:
            personal = data.get('personal_details', {})
            contact.email = personal.get('email')
            contact.phone = personal.get('phone')
            contact.linkedin = personal.get('linkedin')
            contact.github = personal.get('github')
        except:
            pass
        return contact

    def _extract_skills_from_json(self, data: dict) -> List[str]:
        """Extract skills from JSON structure"""
        skills = set()
        try:
            # Direct skills array
            if 'skills' in data and isinstance(data['skills'], list):
                for skill in data['skills']:
                    if isinstance(skill, str) and skill.strip():
                        skills.add(skill.strip())
            
            # From work experience descriptions
            if 'work_experience' in data:
                for exp in data['work_experience']:
                    if 'description' in exp and isinstance(exp['description'], list):
                        for desc in exp['description']:
                            skills.update(self._extract_skills_from_text_content(desc))
        except:
            pass
        return list(skills)

    def _extract_education_from_json(self, data: dict) -> List[Education]:
        """Extract education from JSON structure"""
        education_list = []
        try:
            edu_data = data.get('education', [])
            if not isinstance(edu_data, list):
                edu_data = [edu_data] if edu_data else []
                
            for edu in edu_data:
                if isinstance(edu, dict):
                    education = Education()
                    education.degree = edu.get('degree')
                    education.institution = edu.get('institution')
                    education.field_of_study = edu.get('field_of_study')
                    education.graduation_year = edu.get('graduation_year')
                    if education.degree or education.institution:
                        education_list.append(education)
        except:
            pass
        return education_list

    def _extract_experience_from_json(self, data: dict) -> List[Experience]:
        """Extract experience from JSON structure"""
        experience_list = []
        try:
            work_exp = data.get('work_experience', [])
            if not isinstance(work_exp, list):
                work_exp = [work_exp] if work_exp else []
                
            for exp in work_exp:
                if isinstance(exp, dict):
                    experience = Experience()
                    experience.job_title = exp.get('role') or exp.get('title')
                    experience.company = exp.get('company')
                    experience.duration = exp.get('dates')
                    
                    # Handle description
                    desc = exp.get('description', [])
                    if isinstance(desc, list):
                        experience.description = '\n'.join(desc)
                        experience.responsibilities = desc
                    elif isinstance(desc, str):
                        experience.description = desc
                        experience.responsibilities = [desc]
                    
                    if experience.job_title or experience.company:
                        experience_list.append(experience)
        except:
            pass
        return experience_list

    def _extract_job_details_from_json(self, data: dict) -> JobDetails:
        """Extract job details from JSON structure"""
        return JobDetails()  # Usually not in resume JSON

    def _extract_name_from_text(self, text: str) -> Optional[str]:
        """Extract name from text content"""
        try:
            lines = text.split('\n')[:5]
            for line in lines:
                line = line.strip()
                if (line and len(line.split()) <= 4 and len(line) <= 50 and
                    not any(keyword in line.lower() for keyword in ['resume', 'cv', 'email', '@'])):
                    if nlp:
                        doc = nlp(line)
                        for ent in doc.ents:
                            if ent.label_ == "PERSON":
                                return ent.text.strip()
                    # Fallback: first reasonable line
                    if re.match(r'^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*$', line):
                        return line
        except:
            pass
        return None

    def _extract_contact_from_text(self, text: str) -> Contact:
        """Extract contact from text content"""
        contact = Contact()
        try:
            email_matches = re.findall(self.email_pattern, text)
            if email_matches:
                contact.email = email_matches[0]
            
            phone_matches = re.findall(self.phone_pattern, text)
            if phone_matches:
                phone = phone_matches[0]
                contact.phone = phone if isinstance(phone, str) else phone[0]
        except:
            pass
        return contact

    def _extract_skills_from_text(self, text: str) -> List[str]:
        """Extract skills from text content"""
        return self._extract_skills_from_text_content(text)

    def _extract_skills_from_text_content(self, text: str) -> set:
        """Helper to extract skills from any text"""
        skills = set()
        if not text:
            return skills
            
        text_lower = text.lower()
        for skill, variations in self.skill_keywords.items():
            for variation in variations:
                if variation.lower() in text_lower:
                    skills.add(skill.title())
                    break
        return skills

    def _extract_education_from_text(self, text: str) -> List[Education]:
        """Extract education from text - simplified"""
        education_list = []
        try:
            # Look for degree patterns
            degree_patterns = [
                r'(bachelor|master|phd|b\.s\.?|m\.s\.?).*?(?:in\s+)?([^,\n]+)',
                r'(degree).*?(?:in\s+)?([^,\n]+)'
            ]
            
            for pattern in degree_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    education = Education()
                    education.degree = match[0]
                    education.field_of_study = match[1].strip()
                    education_list.append(education)
                    break  # Take first match
        except:
            pass
        return education_list

    def _extract_experience_from_text(self, text: str) -> List[Experience]:
        """Extract experience from text - simplified"""
        experience_list = []
        try:
            # Look for job title patterns
            lines = text.split('\n')
            for line in lines:
                line = line.strip()
                if any(keyword in line.lower() for keyword in ['developer', 'engineer', 'analyst', 'intern']):
                    experience = Experience()
                    experience.job_title = line
                    experience_list.append(experience)
                    break  # Take first match
        except:
            pass
        return experience_list

    def _extract_job_details_from_text(self, text: str) -> JobDetails:
        """Extract job details from text"""
        return JobDetails()

    def _extract_all_text(self, data) -> str:
        """Extract all text from data structure"""
        all_text = []
        
        def extract_recursive(obj):
            if isinstance(obj, str) and obj.strip():
                all_text.append(obj.strip())
            elif isinstance(obj, list):
                for item in obj:
                    extract_recursive(item)
            elif isinstance(obj, dict):
                for value in obj.values():
                    extract_recursive(value)
        
        extract_recursive(data)
        return ' '.join(all_text)

class SimpleJobProcessor:
    """Simplified job description processor"""
    
    def extract_requirements(self, job_desc: str) -> Dict[str, List[str]]:
        """Extract requirements from job description"""
        requirements = {
            'required_skills': [],
            'preferred_skills': [],
            'education_requirements': [],
            'experience_requirements': [],
            'responsibilities': []
        }
        
        try:
            # Extract skills
            skill_keywords = ['python', 'java', 'machine learning', 'tensorflow', 'sql', 'data science']
            for skill in skill_keywords:
                if skill.lower() in job_desc.lower():
                    requirements['required_skills'].append(skill)
            
            # Extract experience requirements
            exp_matches = re.findall(r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:experience|exp)', job_desc, re.IGNORECASE)
            for match in exp_matches:
                requirements['experience_requirements'].append(f"{match}+ years experience")
            
            # Extract education requirements
            edu_matches = re.findall(r'(bachelor|master|phd|degree)', job_desc, re.IGNORECASE)
            for match in edu_matches:
                requirements['education_requirements'].append(match)
                
        except Exception as e:
            print(f"Error extracting job requirements: {e}")
        
        return requirements

class SimpleMatcher:
    """Simplified matching logic"""

    def __init__(self):
        # Load SBERT model once when matcher is initialized
        try:
            self.sbert_model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            print(f"⚠️ Could not load SBERT model: {e}")
            self.sbert_model = None

    def calculate_overall_match_score(self, resume: ResumeEntity, job_requirements: Dict, job_desc: str) -> Dict[str, float]:
        """Calculate matching scores"""

        # Skill matching
        skill_score = self._calculate_skill_score(
            resume.skills or [],
            job_requirements.get('required_skills', [])
        )

        # Experience matching (simplified)
        exp_score = 0.5 if resume.experience else 0.0

        # Education matching (simplified)
        edu_score = 0.7 if resume.education else 0.4

        # ✅ Semantic similarity using SBERT + cosine
        if self.sbert_model:
            # ---- FIX: Convert Experience objects into text ----
            resume_experience_texts = []
            if resume.experience:
                for exp in resume.experience:
                    if hasattr(exp, "job_title") and exp.job_title:
                        resume_experience_texts.append(exp.job_title)
                    if hasattr(exp, "company") and exp.company:
                        resume_experience_texts.append(exp.company)
                    if hasattr(exp, "description") and exp.description:
                        resume_experience_texts.append(exp.description)

            resume_text = " ".join(resume.skills or []) + " " + " ".join(resume_experience_texts)
            jd_text = " ".join(job_requirements.get('required_skills', [])) + " " + job_desc

            embeddings = self.sbert_model.encode([resume_text, jd_text])
            semantic_sim = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        else:
            semantic_sim = 0.5  # fallback if model unavailable

        # Overall score 
        overall_score = (
            skill_score * 0.2 +
            exp_score * 0.15 +
            edu_score * 0.15+
            semantic_sim * 0.5
        )

        return {
            'overall_score': float(overall_score),
            'skill_score': float(skill_score),
            'experience_score': float(exp_score),
            'education_score': float(edu_score),
            'semantic_similarity': float(semantic_sim)
        }

    def _calculate_skill_score(self, resume_skills: List[str], required_skills: List[str]) -> float:
        """Calculate skill matching score"""
        if not resume_skills or not required_skills:
            return 0.0

        matches = 0
        for req_skill in required_skills:
            for resume_skill in resume_skills:
                if (req_skill.lower() in resume_skill.lower() or
                    resume_skill.lower() in req_skill.lower()):
                    matches += 1
                    break

        return min(matches / len(required_skills), 1.0)


class SimpleConfidenceCalculator:
    """Simplified confidence calculation"""
    
    def calculate_metrics(self, scores: Dict[str, float], job_requirements: Dict) -> Dict[str, float]:
        """Calculate confidence metrics"""
        
        overall_score = scores['overall_score']
        
        # Simple metrics based on overall score
        precision = min(overall_score + 0.1, 1.0)
        recall = overall_score
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        confidence = overall_score
        
        return {
            'precision': round(float(precision), 3),
            'recall': round(float(recall), 3),
            'f1_score': round(float(f1_score), 3),
            'confidence': round(float(confidence), 3)
        }

class FixedResumeRankingSystem:
    """Fixed resume ranking system"""
    
    def __init__(self):
        self.extractor = FixedResumeInformationExtractor()
        self.job_processor = SimpleJobProcessor()
        self.matcher = SimpleMatcher()
        self.confidence_calculator = SimpleConfidenceCalculator()

    def process_resume_file(self, file_path: str) -> dict:
        """Process a resume file"""
        print(f"Processing: {os.path.basename(file_path)}")
        
        content = smart_file_loader(file_path)
        
        if isinstance(content, dict):
            return content
        elif isinstance(content, str) and content.strip():
            return {"raw_text": content, "format": "text"}
        else:
            return {"error": "Could not read file content"}

    def process_job_file(self, file_path: str) -> str:
        """Process job description file"""
        print(f"Processing job description: {os.path.basename(file_path)}")
        
        content = smart_file_loader(file_path)
        
        if isinstance(content, dict):
            return self._extract_text_from_job_json(content)
        elif isinstance(content, str):
            return content
        else:
            return ""

    def _extract_text_from_job_json(self, job_data: dict) -> str:
        """Extract text from job JSON"""
        text_parts = []
        
        def extract_text(obj):
            if isinstance(obj, str) and obj.strip():
                text_parts.append(obj.strip())
            elif isinstance(obj, list):
                for item in obj:
                    extract_text(item)
            elif isinstance(obj, dict):
                for value in obj.values():
                    extract_text(value)
        
        extract_text(job_data)
        return ' '.join(text_parts)

    def process_single_resume_file(self, resume_file_path: str, job_description: str) -> Dict:
        """Process a single resume file"""
        
        try:
            print(f"\nProcessing: {os.path.basename(resume_file_path)}")
            
            # Load resume
            resume_data = self.process_resume_file(resume_file_path)
            if 'error' in resume_data:
                return None
            
            # Extract entities
            if resume_data.get('format') == 'text':
                resume_entity = self.extractor.extract_entities(resume_data['raw_text'])
            else:
                resume_entity = self.extractor.extract_entities(resume_data)
            
            # Process job requirements
            job_requirements = self.job_processor.extract_requirements(job_description)
            
            # Calculate scores
            match_scores = self.matcher.calculate_overall_match_score(
                resume_entity, job_requirements, job_description
            )
            
            confidence_metrics = self.confidence_calculator.calculate_metrics(
                match_scores, job_requirements
            )
            
            # Generate recommendation
            overall_score = match_scores['overall_score']
            if overall_score >= 0.7:
                recommendation = "STRONG RECOMMEND"
            elif overall_score >= 0.5:
                recommendation = "RECOMMEND"
            elif overall_score >= 0.3:
                recommendation = "CONSIDER"
            else:
                recommendation = "NOT RECOMMENDED"
            
            # Return a dictionary with all processed data
            return {
                'resume_entity': asdict(resume_entity),
                'match_scores': match_scores,
                'confidence_metrics': confidence_metrics,
                'recommendation': recommendation,
                'file_path': resume_file_path
            }
            
        except Exception as e:
            print(f"Error processing {resume_file_path}: {e}")
            return None

    # --- MODIFIED METHOD ---
    def rank_multiple_files(self, resume_paths: List[str], job_path: str) -> List[Dict]:
        """Rank multiple resume files and return a simplified list of scores."""
        
        job_description = self.process_job_file(job_path)
        if not job_description:
            print("ERROR: Could not process job description")
            return []
        
        results = []
        for i, resume_path in enumerate(resume_paths):
            if os.path.exists(resume_path):
                result = self.process_single_resume_file(resume_path, job_description)
                if result:
                    result['filename'] = os.path.basename(resume_path)
                    results.append(result)
            else:
                print(f"File not found: {resume_path}")
        
        # Sort by overall score in descending order
        results.sort(key=lambda x: x['match_scores']['overall_score'], reverse=True)
        
        # Create a simplified list of results, which is JSON-serializable
        simplified_results = []
        for rank, result in enumerate(results, 1):
            simplified_results.append({
                'rank': rank,
                'filename': result['filename'],
                'overall_score': result['match_scores']['overall_score'],
                'recommendation': result['recommendation'],
                'details': {
                    'skill_score': result['match_scores']['skill_score'],
                    'experience_score': result['match_scores']['experience_score'],
                    'semantic_similarity': result['match_scores']['semantic_similarity']
                }
            })
            
        return simplified_results


def test_system():
    """Test the system with sample data"""
    print("Testing Fixed Resume Ranking System...")
    
    system = FixedResumeRankingSystem()
    
    # Sample data
    sample_resume = {
        "personal_details": {
            "name": "John Doe",
            "email": "john@example.com"
        },
        "skills": ["Python", "Machine Learning", "Data Analysis"],
        "work_experience": [{
            "role": "Data Scientist",
            "company": "Tech Corp",
            "description": ["Built ML models", "Analyzed data"]
        }],
        "education": [{
            "degree": "Bachelor's in Computer Science",
            "institution": "Tech University"
        }]
    }
    
    job_desc = "Data Scientist position requiring Python, Machine Learning, and Bachelor's degree"
    
    try:
        # Test entity extraction
        entity = system.extractor.extract_entities(sample_resume)
        requirements = system.job_processor.extract_requirements(job_desc)
        scores = system.matcher.calculate_overall_match_score(entity, requirements, job_desc)
        
        print(f"Test successful!")
        print(f"Overall Score: {scores['overall_score']:.3f}")
        print(f"Skills Score: {scores['skill_score']:.3f}")
        
        return True
    except Exception as e:
        print(f"Test failed: {e}")
        return False
    
import os
from glob import glob

def get_latest_upload_paths(base_folder="temp_uploads"):
    # get all subfolders in temp_uploads
    subfolders = [f.path for f in os.scandir(base_folder) if f.is_dir()]
    if not subfolders:
        raise FileNotFoundError("No subfolders found in temp_uploads")

    # pick the most recently created folder
    latest_folder = max(subfolders, key=os.path.getctime)

    # collect resumes from staged_cvs
    staged_cvs_folder = os.path.join(latest_folder, "staged_cvs")
    resume_file_paths = glob(os.path.join(staged_cvs_folder, "*.pdf"))

    # pick the job description (assume just one PDF in latest_folder)
    job_files = glob(os.path.join(latest_folder, "*.pdf"))
    if not job_files:
        raise FileNotFoundError("No job description PDF found in latest upload folder")
    job_file_path = job_files[0]

    return job_file_path, resume_file_paths

# --- NEW: Console printer for results ---
def print_results(results):
    """Pretty-print the ranking results to console."""
    if not results:
        print("No results generated")
        return

    print("\n" + "="*60)
    print("RANKING RESULTS")
    print("="*60)

    for result in results:
        filename = result['filename']
        score = result['overall_score']
        recommendation = result['recommendation']

        print(f"#{result['rank']}. {filename}")
        print(f"    Score: {score:.3f} - {recommendation}")
        print(f"    Skills: {result['details']['skill_score']:.3f} | "
              f"Experience: {result['details']['experience_score']:.3f} | "
              f"Semantic: {result['details']['semantic_similarity']:.3f}")
        print()


# --- MODIFIED FUNCTION ---
def run_resume_ranker(job_file_path: str, resume_file_paths: list[str]) -> list[dict]:
    """
    Run the resume ranking system and return a JSON-serializable list of results.
    Returns an empty list on failure.
    """
    # Test system first
    if not test_system():
        print("System test failed")
        return []

    system = FixedResumeRankingSystem()

    # Validate inputs
    if not os.path.exists(job_file_path):
        print(f"Job description file not found: {job_file_path}")
        return []

    valid_resumes = [p for p in resume_file_paths if os.path.exists(p)]
    if not valid_resumes:
        print("No resume files found.")
        return []

    try:
        # rank_multiple_files now returns the simplified list directly
        results = system.rank_multiple_files(valid_resumes, job_file_path) or []
        return results
    except Exception as e:
        print(f"An unexpected error occurred during ranking: {e}")
        return []


def main():
    """Standalone testing: uses latest temp_uploads/* folder automatically."""
    try:
        job_file_path, resume_file_paths = get_latest_upload_paths("temp_uploads")
        # The outcome is now the list of results directly
        results = run_resume_ranker(job_file_path, resume_file_paths)

        if not results:
            print("="*60)
            print("FIXED RESUME RANKING SYSTEM")
            print("="*60)
            print("Error: No results were returned from the ranker.")
            return

        # Pretty-print results for CLI
        print_results(results)
    except FileNotFoundError as e:
        print(f"Error finding files: {e}")
    except Exception as e:
        print(f"An unexpected error occurred in main: {e}")


if __name__ == "__main__":
    main()