import asyncio
import datetime
import inspect
import json
import logging
import math
import os
import re
import sys
import time
import traceback
import uuid
import warnings
warnings.filterwarnings("ignore")

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_CURRENT_DIR)
if _CURRENT_DIR not in sys.path:
    sys.path.insert(0, _CURRENT_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.ext.asyncio import AsyncSession

try:
    from backend.database import (
        init_db,
        close_db,
        get_db,
        log_chat_interaction,
        log_unresolved_intent,
        get_unresolved_queries,
        mark_query_resolved,
        get_user_birth_details_from_db,
    )
except ImportError:
    from database import (
        init_db,
        close_db,
        get_db,
        log_chat_interaction,
        log_unresolved_intent,
        get_unresolved_queries,
        mark_query_resolved,
        get_user_birth_details_from_db,
    )

from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from google import genai
from google.genai import types
from pydantic import BaseModel
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

GEMINI_SAFETY_SETTINGS = [
    types.SafetySetting(
        category=category,
        threshold=types.HarmBlockThreshold.BLOCK_NONE,
    )
    for category in (
        types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
    )
]

try:
    from router import DOMAIN_KEYWORDS, IntentRouter
except ImportError:
    from backend.router import DOMAIN_KEYWORDS, IntentRouter

try:
    from backend.normalize import normalize_api_response, normalize_dasha_response
except ImportError:
    from normalize import normalize_api_response, normalize_dasha_response

try:
    from backend.reasoning.interpretation import build_interpretation_analysis
except ImportError:
    from reasoning.interpretation import build_interpretation_analysis

try:
    from backend.reasoning.pipeline_helper import execute_full_deterministic_pipeline
except ImportError:
    from reasoning.pipeline_helper import execute_full_deterministic_pipeline

try:
    from backend.reasoning.mode_selector import select_answer_mode
except ImportError:
    from reasoning.mode_selector import select_answer_mode

try:
    from backend.reasoning.answer_synthesizer import guard_deterministic_claims
except ImportError:
    from reasoning.answer_synthesizer import guard_deterministic_claims

try:
    from backend.reasoning.llm_renderer import (
        STRICT_RENDERER_SYSTEM_INSTRUCTION,
        get_renderer_system_instruction,
        select_renderer_tier,
        build_compact_evidence_package,
        format_llm_assisted_prompt,
        estimate_tokens
    )
except ImportError:
    from reasoning.llm_renderer import (
        STRICT_RENDERER_SYSTEM_INSTRUCTION,
        get_renderer_system_instruction,
        select_renderer_tier,
        build_compact_evidence_package,
        format_llm_assisted_prompt,
        estimate_tokens
    )

try:
    from backend.router.pipeline import route_question
except ImportError:
    from router.pipeline import route_question

try:
    from backend.reasoning.token_logger import (
        print_llm_call_report,
        print_request_total_report,
        print_no_llm_call_report,
        print_evidence_observability_report
    )
except ImportError:
    from reasoning.token_logger import (
        print_llm_call_report,
        print_request_total_report,
        print_no_llm_call_report,
        print_evidence_observability_report
    )

try:
    from backend.router.decision_trace import record_production_decision_trace
except ImportError:
    from router.decision_trace import record_production_decision_trace

try:
    from backend.reasoning.question_registry import get_question_strategy
except ImportError:
    from reasoning.question_registry import get_question_strategy

try:
    from backend.reasoning.evidence_evaluator import evaluate_evidence_availability
except ImportError:
    from reasoning.evidence_evaluator import evaluate_evidence_availability

try:
    from backend.reasoning.decomposer import decompose_and_synthesize_multidomain
except ImportError:
    from reasoning.decomposer import decompose_and_synthesize_multidomain

try:
    from backend.reasoning.rule_coverage import evaluate_rule_coverage, get_unsupported_limitation_response, is_unsupported_boundary_query
except ImportError:
    from reasoning.rule_coverage import evaluate_rule_coverage, get_unsupported_limitation_response, is_unsupported_boundary_query

try:
    from backend.domain_filter import check_domain_prefilter, FilterAction, OUT_OF_SCOPE_RESPONSE
except ImportError:
    from domain_filter import check_domain_prefilter, FilterAction, OUT_OF_SCOPE_RESPONSE

try:
    from backend.abuse_guardrail import (
        abuse_tracker,
        issue_secure_session_token,
        validate_secure_session_token,
        attach_session_cookie,
        SESSION_COOKIE_NAME,
        WARNING_TEMPLATE,
        TERMINATED_MESSAGE
    )
except ImportError:
    from abuse_guardrail import (
        abuse_tracker,
        issue_secure_session_token,
        validate_secure_session_token,
        attach_session_cookie,
        SESSION_COOKIE_NAME,
        WARNING_TEMPLATE,
        TERMINATED_MESSAGE
    )

try:
    from backend.faq_engine import (
        match_educational_faq,
        is_faq_eligible_query,
        classify_faq_eligibility,
        FAQEligibilityOutcome,
        EXCLUDED_PREDICTIVE_KEYS,
    )
except ImportError:
    from faq_engine import (
        match_educational_faq,
        is_faq_eligible_query,
        classify_faq_eligibility,
        FAQEligibilityOutcome,
        EXCLUDED_PREDICTIVE_KEYS,
    )

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

try:
    from backend.reasoning.direct_fact_engine import is_direct_fact_query, extract_direct_fact
except ImportError:
    from reasoning.direct_fact_engine import is_direct_fact_query, extract_direct_fact

try:
    from backend.router.semantic_parser import analyze_query_intent
    from backend.router.capability_gate import evaluate_capability, ExecutionPath
except ImportError:
    try:
        from router.semantic_parser import analyze_query_intent
        from router.capability_gate import evaluate_capability, ExecutionPath
    except ImportError:
        analyze_query_intent = None
        evaluate_capability = None
        ExecutionPath = None

try:
    from backend.llm_router import stream_cascading_router, trim_to_last_sentence
except ImportError:
    from llm_router import stream_cascading_router, trim_to_last_sentence

try:
    from backend.intent_router import (
        classify_query_intent,
        is_garbage_or_special_char_input,
        check_profanity_guardrail,
        is_hinglish_query,
        GARBAGE_REFUSAL_MESSAGE,
        PROFANITY_REFUSAL_MESSAGE,
        IntentClassificationResult,
    )
except ImportError:
    from intent_router import (
        classify_query_intent,
        is_garbage_or_special_char_input,
        check_profanity_guardrail,
        is_hinglish_query,
        GARBAGE_REFUSAL_MESSAGE,
        PROFANITY_REFUSAL_MESSAGE,
        IntentClassificationResult,
    )

try:
    from backend.astrology.house_engine import (
        is_house_query,
        extract_house_number,
        synthesize_house_analysis,
        qualifies_for_direct_house_fact,
    )
except ImportError:
    from astrology.house_engine import (
        is_house_query,
        extract_house_number,
        synthesize_house_analysis,
        qualifies_for_direct_house_fact,
    )

FRONTEND_PATH = os.path.join(BASE_DIR, "..", "frontend", "index.html")

load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
load_dotenv(override=True)

logger = logging.getLogger(__name__)
RATE_LIMIT_STORAGE_URI = os.getenv("RATE_LIMIT_STORAGE_URI", "memory://")
limiter = Limiter(key_func=get_remote_address, storage_uri=RATE_LIMIT_STORAGE_URI)

app = FastAPI(
    title="Astrology AI Chatbot & External API Backend",
    description="FastAPI service optimized for dynamic, user-specific AI predictions."
)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
async def rate_limit_exceeded_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    client_ip = get_remote_address(request)
    print(f"[RENDER WARNING] Rate limit exceeded (429) for client IP: {client_ip}", flush=True)
    logger.warning("[RENDER WARNING] Rate limit exceeded (429) for client IP: %s", client_ip)
    return JSONResponse(
        status_code=429,
        content={"error": "Too many requests. Please wait a minute before asking another question."},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_db_event():
    """Initialize PostgreSQL database tables on FastAPI startup."""
    try:
        await init_db()
        logger.info("[DATABASE] PostgreSQL asynchronous database initialized successfully.")
    except Exception as exc:
        logger.error("[DATABASE ERROR] Startup database initialization error: %s", exc, exc_info=True)


@app.on_event("shutdown")
async def shutdown_db_event():
    """Dispose PostgreSQL engine connections on FastAPI shutdown."""
    try:
        await close_db()
        logger.info("[DATABASE] PostgreSQL asynchronous database engine disposed.")
    except Exception as exc:
        logger.warning("[DATABASE WARNING] Shutdown database error: %s", exc)



def label_answer_source(answer: str, source: str, model_name: Optional[str] = None) -> str:
    """Returns a clean, user-facing answer with provenance badges, calculation footers, and asterisks stripped."""
    if not answer:
        return ""
    try:
        from backend.response_formatter import clean_astrology_response
        return clean_astrology_response(answer)
    except ImportError:
        try:
            from response_formatter import clean_astrology_response
            return clean_astrology_response(answer)
        except ImportError:
            res = re.sub(r"^\s*\[[^\]]+\]\s*", "", answer).strip()
            res = re.sub(r"\n*\s*\*?\[Calculation:[^\]]+\]\*?", "", res, flags=re.IGNORECASE).strip()
            return res.replace("*", "").strip()




def backend_error_payload(query: str) -> Dict[str, Any]:
    answer = "Sorry, I couldn't generate a response right now. Please try again shortly."
    return {"answer": label_answer_source(answer, "Backend"), "related_questions": []}


def is_daily_gemini_quota_error(error: Exception) -> bool:
    error_message = str(error).casefold()
    return (
        ("free_tier_requests" in error_message or "perday" in error_message)
        and ("quota" in error_message or "resource_exhausted" in error_message)
    )


def gemini_error_message(error: Exception, query: str) -> str:
    if is_daily_gemini_quota_error(error):
        answer = (
            "Gemini's daily free-tier quota for this model has been reached. "
            "Please try again after the quota resets or enable billing/increase the project quota."
        )
        return label_answer_source(answer, "Backend")

    status_code = getattr(error, "code", None) or getattr(error, "status_code", None)
    if status_code == 429:
        answer = "Gemini is temporarily rate limited. Please wait a moment and try again."
        return label_answer_source(answer, "Backend")

    return backend_error_payload(query)["answer"]


def is_retryable_gemini_error(error: Exception) -> bool:
    status_codes = [
        getattr(error, "code", None),
        getattr(error, "status_code", None),
        getattr(getattr(error, "response", None), "status_code", None),
    ]
    for status_code in status_codes:
        if status_code is None:
            continue
        try:
            status_code = int(status_code)
        except (TypeError, ValueError):
            continue
        if status_code in (404, 429) or 500 <= status_code <= 599:
            return True

    error_type = type(error).__name__.casefold()
    error_message = str(error).casefold()
    return (
        isinstance(error, (TimeoutError, ConnectionError, requests.RequestException))
        or any(token in error_type for token in ("timeout", "connect", "network"))
        or any(token in error_message for token in ("timed out", "connection reset", "temporarily unavailable", "not_found", "not found", "no longer available"))
    )

# Initialize Google GenAI Client
gemini_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
gemini_client = None
if gemini_api_key:
    try:
        gemini_client = genai.Client(api_key=gemini_api_key)
        print("[OK] Google GenAI Client configured successfully.")
    except Exception as e:
        print(f"[WARNING] Failed to initialize Google GenAI Client: {e}")
else:
    print("[WARNING] GOOGLE_API_KEY or GEMINI_API_KEY is missing. Gemini responses will be unavailable.")

FREE_ASTROLOGY_KEY = os.getenv("FREE_ASTROLOGY_API_KEY") or os.getenv("FREE_ASTROLOGY_KEY")
PROKERALA_CLIENT_ID = os.getenv("PROKERALA_CLIENT_ID")
PROKERALA_CLIENT_SECRET = os.getenv("PROKERALA_CLIENT_SECRET")

router_model_path = (
    os.path.join(BASE_DIR, "astrology_predict_model.pkl")
    if os.path.exists(os.path.join(BASE_DIR, "astrology_predict_model.pkl"))
    else "astrology_predict_model.pkl"
)
router = IntentRouter(router_model_path)

# ------------------------------------------------------------------
# Hinglish → English Normalization Map
# Maps common Hinglish/Hindi words used by Indian users to their
# English equivalents so all matchers & routers work uniformly.
# ------------------------------------------------------------------
HINGLISH_MAP: Dict[str, str] = {
    # Greetings
    "namaste": "hello", "namaskar": "hello", "jai hind": "hello",
    "shukriya": "thank you", "dhanyawad": "thank you",
    "theek hai": "okay", "thik hai": "okay", "bilkul": "absolutely",
    # Career / Job
    "naukri": "job", "nokri": "job", "kaam": "work", "vyapar": "business",
    "dhandha": "business", "rojgar": "employment", "udyog": "business",
    "kab milegi naukri": "when will i get job", "promotion milega": "will i get promotion",
    "job milegi": "will i get job", "job chahiye": "i want a job",
    "safalta": "success", "tarakki": "promotion", "tarrakki": "promotion",
    "vyavsay": "business", "parishram": "hard work",
    # Finance / Money
    "paisa": "money", "paise": "money", "dhan": "wealth", "sampatti": "property",
    "nivesh": "investment", "bachat": "savings", "karz": "debt", "karja": "loan",
    "ameer": "rich", "daulat": "wealth", "kamao": "earn", "kamayi": "income",
    "paisa aayega": "will i get money", "paise ki problem": "financial problem",
    # Marriage / Relationship
    "shaadi": "marriage", "shadi": "marriage", "vivah": "marriage",
    "rishta": "relationship", "pyaar": "love", "prem": "love",
    "dulhan": "bride", "dulha": "groom", "patni": "wife", "pati": "husband",
    "jeevan saathi": "life partner", "saathi": "partner",
    "kab hogi shaadi": "when will i get married", "shaadi kab hogi": "when will i get married",
    "love marriage hogi": "will i have love marriage",
    # Health
    "sehat": "health", "swasthya": "health", "bimari": "disease",
    "dard": "pain", "ilaj": "treatment", "dawai": "medicine",
    "tanav": "stress", "chinta": "anxiety", "depression": "depression",
    "theek honga": "will i recover", "sehat kaisi rahegi": "how is my health",
    # Travel
    "yatra": "travel", "safar": "journey", "videsh": "foreign",
    "videsh jana": "go abroad", "bahar jana": "go abroad",
    "pardesh": "foreign land", "desh chhodna": "relocate abroad",
    # Education
    "padhai": "education", "shiksha": "education", "pariksha": "exam",
    "imtihan": "exam", "college": "college", "degree": "degree",
    "pass honga": "will i pass exam", "fail honga": "will i fail exam",
    # Children / Family
    "bachcha": "child", "baccha": "child", "bacche": "children", "santaan": "children",
    "beta": "son", "beti": "daughter", "ghar": "home", "parivar": "family",
    "maa": "mother", "baap": "father", "maa baap": "parents",
    # Astrology terms
    "kundali": "birth chart", "janam patri": "birth chart", "janampatri": "birth chart",
    "rashi": "moon sign", "lagna": "ascendant", "graha": "planet",
    "shani": "saturn", "mangal": "mars", "guru": "jupiter",
    "surya": "sun", "chandra": "moon", "budh": "mercury",
    "shukra": "venus", "rahu": "rahu", "ketu": "ketu",
    "dasha": "dasha", "mahadasha": "mahadasha", "sade sati": "sade sati",
    "upay": "remedy", "totka": "remedy", "mantra": "mantra",
    "puja": "puja", "ratna": "gemstone",
    # General question words
    "kab": "when", "kya": "what", "kyun": "why", "kaisa": "how",
    "kaisi": "how", "kitna": "how much", "kaise": "how",
    "hoga": "will happen", "hogi": "will happen", "milega": "will get",
    "milegi": "will get", "chahiye": "want", "batao": "tell me",
    "bata do": "please tell", "karo": "do", "mera": "my", "meri": "my",
    "mujhe": "me", "acha": "good", "achha": "good",
    "sambhavna": "possibility", "sambhavana": "possibility",
    # Common domain typos & spelling variations
    "marriead": "married", "marrige": "marriage", "marage": "marriage",
    "marred": "married", "marriag": "marriage", "marriges": "marriages",
    "weding": "wedding", "spous": "spouse",
    "finiacial": "financial", "finacial": "financial", "financail": "financial",
    "finances": "finance", "salery": "salary", "incom": "income",
    "wealthh": "wealth", "carer": "career", "carear": "career",
    "karer": "career", "promtion": "promotion", "promotn": "promotion",
    "busines": "business", "bizness": "business", "profesion": "profession",
    "helth": "health", "anxeity": "anxiety", "anxiet": "anxiety",
    "desease": "disease", "forein": "foreign", "foriegn": "foreign",
    "abroade": "abroad",
}


def normalize_hinglish(text: str) -> str:
    """Normalize Hinglish/Hindi words to English equivalents for uniform processing.
    Handles multi-word phrases first (longest match priority), then single words.
    """
    normalized = text.lower().strip()
    # Sort by length descending so longer phrases replace before single words
    sorted_map = sorted(HINGLISH_MAP.items(), key=lambda x: len(x[0]), reverse=True)
    for hindi, english in sorted_map:
        normalized = re.sub(r'\b' + re.escape(hindi) + r'\b', english, normalized)
    return normalized


def is_hinglish_query(text: str) -> bool:
    """Detect Hinglish using normalized vocabulary, comprehensive Hindi markers, and phrase patterns."""
    try:
        from backend.intent_router import is_hinglish_query as _enhanced_hinglish
        return _enhanced_hinglish(text)
    except Exception:
        if normalize_hinglish(text).casefold() != text.casefold():
            return True
        hindi_markers = {
            "aap", "aapka", "aapki", "aapke", "hai", "hain", "ho", "hoga", "hogi",
            "ka", "ki", "ke", "ko", "kya", "kab", "kaise", "kyun", "mein", "nahi",
            "raha", "rahi", "rahe", "mujhe", "mera", "meri", "mere", "chahiye",
            "sakta", "sakti", "sakte", "badhega", "badhegi", "milega", "batao",
        }
        words = set(re.findall(r"\b[\w']+\b", text.casefold()))
        return bool(words & hindi_markers)


SEMANTIC_DOMAIN_SENTENCES = {
    "career": "Career promotion job switch raise salary increase work profession business employment interview engineering software management transition role change move from",
    "marriage": "Marriage wedding relationship breakup partner spouse love life commitment compatibility",
    "wealth": "Money finance property real estate home purchase loan debt investment savings income",
    "health": "Mental stress anxiety burnout peace of mind health illness fitness recovery wellness",
    "travel": "Travel relocation moving abroad foreign country visa trip journey overseas",
    "education": "Education studying exams college university degree learning scholarship academic goals",
    "children": "Children family pregnancy baby parenthood son daughter fertility family planning",
}
SEMANTIC_DOMAIN_THRESHOLD = 0.35
_domain_embedder: Any = None
_domain_embeddings: Any = None
_embedding_model_unavailable = False


def _infer_embedding_domain(query: str) -> Optional[str]:
    """Classify an otherwise-unmatched query with cached local sentence embeddings."""
    global _domain_embedder, _domain_embeddings, _embedding_model_unavailable
    if _embedding_model_unavailable or not query.strip():
        return None

    try:
        from sentence_transformers import SentenceTransformer, util

        if _domain_embedder is None:
            _domain_embedder = SentenceTransformer("all-MiniLM-L6-v2")
            _domain_embeddings = _domain_embedder.encode(
                list(SEMANTIC_DOMAIN_SENTENCES.values()),
                convert_to_tensor=True,
            )

        query_embedding = _domain_embedder.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(query_embedding, _domain_embeddings)[0]
        best_index = int(scores.argmax().item())
        if float(scores[best_index].item()) > SEMANTIC_DOMAIN_THRESHOLD:
            return list(SEMANTIC_DOMAIN_SENTENCES)[best_index]
    except Exception as error:
        _embedding_model_unavailable = True
        print(f"[WARNING] Semantic embedding domain matcher unavailable: {error}")
    return None


def infer_semantic_domain(query: str) -> Optional[str]:
    """Infer the domain from a query even when exact keywords don't match.
    Uses fuzzy string similarity against known domain anchor words.
    Returns a domain string or None if confidence is too low.
    """
    DOMAIN_ANCHORS = {
        "career": ["career", "job", "work", "profession", "business", "employment",
                   "promotion", "salary", "office", "company", "interview", "resign"],
        "marriage": ["marriage", "wedding", "love", "spouse", "partner", "relationship",
                     "husband", "wife", "compatibility", "soulmate", "commitment"],
        "wealth": ["money", "finance", "wealth", "investment", "property", "savings",
                   "income", "profit", "debt", "loan", "rich", "earn"],
        "health": ["health", "disease", "illness", "fitness", "stress", "pain",
                   "anxiety", "wellness", "recovery", "medicine", "doctor"],
        "travel": ["travel", "journey", "abroad", "foreign", "visa", "trip",
                   "relocate", "overseas", "settle", "migration"],
        "education": ["education", "study", "exam", "college", "degree", "university",
                      "learning", "scholarship", "academic", "school"],
        "children": ["child", "children", "baby", "pregnancy", "son", "daughter",
                     "family", "parents", "progeny", "conception"],
    }

    normalized_query = query.lower()
    if _is_generic_work_reference(normalized_query):
        return "general"

    words = normalized_query.split()
    best_domain = None
    best_score = 0.0
    FUZZY_THRESHOLD = 0.72

    for word in words:
        if len(word) < 3:
            continue
        for domain, anchors in DOMAIN_ANCHORS.items():
            for anchor in anchors:
                ratio = SequenceMatcher(None, word, anchor).ratio()
                if ratio > best_score and ratio >= FUZZY_THRESHOLD:
                    best_score = ratio
                    best_domain = domain

    return best_domain or _infer_embedding_domain(query)


def _has_strong_career_context(text: str) -> bool:
    """Return True only when the query contains explicit career-related terms."""
    career_terms = [
        "career", "job", "promotion", "salary", "business", "employment",
        "office", "workplace", "company", "profession", "interview", "boss",
        "colleague", "resume", "remote", "hybrid", "freelance", "naukri",
        "naukari", "professionally"
    ]
    return any(re.search(r"\b" + re.escape(term) + r"\b", text) for term in career_terms)


def _is_generic_work_reference(text: str) -> bool:
    """Return True when 'work' is being used as a generic verb/process, not a career cue."""
    if not text:
        return False
    generic_patterns = [
        r"\b(?:how|what|why|who|which|where|when)\s+(?:do(?:es)?|did|can|could|is|are|was|were|will)\s+.*\bwork\b",
        r"\b(?:this|that|the|app|chatbot|website|site|system|service|platform|product|tool|software|bot)\s+work\b",
    ]
    if any(re.search(pattern, text) for pattern in generic_patterns):
        return True
    return "work" in text and not _has_strong_career_context(text)


def infer_query_domains(
    query: str,
    primary_domain: Optional[str] = None,
    *,
    include_semantic_fallback: bool = True,
) -> List[str]:
    """Return every explicit question domain while preserving a router fallback."""
    normalized = normalize_hinglish(query).casefold()
    career_keywords = [
        "career", "careers", "job", "jobs", "profession", "business",
        "promotion", "salary", "boss", "colleague", "freelance", "freelancing",
        "employment", "remote", "hybrid", "co-founder", "cofounder", "office",
        "workplace", "company", "interview"
    ]
    signals = {
        "career": career_keywords + ["work"],
        "marriage": ["marriage", "wedding", "love", "spouse", "partner", "relationship", "relationships", "husband", "wife"],
        "wealth": ["money", "finance", "finances", "wealth", "investment", "investments", "property", "savings", "income", "debt", "loan", "esop", "rsu", "equity", "stock", "shares", "cash", "liquidity"],
        "health": ["health", "disease", "illness", "fitness", "stress", "burnout", "anxiety", "recovery", "medicine"],
        "travel": ["travel", "journey", "abroad", "foreign", "visa", "relocation", "relocate", "migration", "trips"],
        "education": ["education", "study", "studies", "exam", "exams", "college", "degree", "university", "scholarship"],
        "children": ["child", "children", "baby", "pregnancy", "son", "daughter", "family", "parenthood"],
    }
    career_has_context = any(re.search(r"\b" + re.escape(keyword) + r"\b", normalized) for keyword in career_keywords)
    domains = []
    for domain, keywords in signals.items():
        if domain == "career":
            if "work" in keywords and _is_generic_work_reference(normalized):
                keywords = [keyword for keyword in keywords if keyword != "work"]
            if any(re.search(r"\b" + re.escape(keyword) + r"\b", normalized) for keyword in keywords):
                domains.append(domain)
            continue
        if any(re.search(r"\b" + re.escape(keyword) + r"\b", normalized) for keyword in keywords):
            domains.append(domain)

    office_politics = re.search(
        r"\b(office|workplace|work)\s+(?:mein\s+|ki\s+|ke\s+|ka\s+|at\s+|in\s+)?politics\b|"
        r"\bpolitics\s+(at|in)\s+(the\s+)?(office|workplace)\b",
        normalized
    )
    if office_politics and "career" not in domains:
        domains.insert(0, "career")
    if not domains:
        if primary_domain in signals:
            domains.append(primary_domain)
        elif not include_semantic_fallback:
            domains.append("general")
        else:
            inferred = infer_semantic_domain(normalized)
            domains.append(inferred or "general")
    return domains


# ------------------------------------------------------------------
# Indirect / Paraphrased Intent Resolver
# Handles "ghuma-fira" questions — roundabout, vague, or indirect
# queries where the user doesn't state their topic explicitly.
# ------------------------------------------------------------------
INDIRECT_PATTERNS: List[Tuple[List[str], str]] = [
    # Career / Future
    (["kal kaisa rahega", "kal acha rahega", "kal kuch acha", "aage kya hoga",
      "future kaisa", "aage kya aane wala", "life mein kuch hoga", "kab tak",
      "kuch acha hoga", "achhe din aayenge", "sab theek hoga", "sab theek ho jayega",
      "i am not feeling good about life", "nothing is going well", "when things improve",
      "when will things get better", "life is hard", "struggling in life",
      "bahut mushkil chal raha", "mushkil waqt", "bura waqt kab khatam",
      "kab tak takleef rahegi", "dukh kab khatam", "pareshan hoon",
      "chinta ho rahi hai", "tension mein hoon", "stress mein hoon",
      "feel hopeless", "feel lost", "don't know what to do",
      "kya karun", "kya karna chahiye", "samajh nahi aa raha",
      "when will my time come", "mera waqt kab aayega", "mera accha time kab aayega",
      "kuch nahi ho raha", "koi result nahi aa raha", "mehnat bekar ja rahi hai"],
     "life_outlook"),

    # Career indirect
    (["koi opportunity nahi mil rahi", "job nahi lag rahi", "interview mein fail",
      "koi kaam nahi chal raha", "business mein nuksan", "loss in business",
      "office mein problem", "boss ke saath problem", "colleagues ke saath",
      "professionally kuch nahi ho raha", "career mein stuck", "stuck in career",
      "no growth", "not growing", "no progress", "koi progress nahi",
      "mehnat ka fal nahi mil raha", "hard work not paying off",
      "i work so hard but nothing works", "tried everything for job",
      "government job nahi mil rahi", "private job bhi nahi",
      "kab milega mujhe safalta", "safalta kab milegi"],
     "career"),

    # Money indirect
    (["paise ki kami", "ghar ka kharcha nahi chal raha", "financially weak",
      "financially struggling", "koi income nahi", "hath tang hai",
      "budget tight hai", "zyada kharcha ho raha", "paise nahi bache",
      "debt mein hoon", "karz uthana pad raha", "loan nahi utar raha",
      "khud ko financially stable karna chahta", "money problem",
      "wealth nahi aa rahi", "prosperity nahi hai"],
     "wealth"),

    # Marriage / Relationship indirect
    (["akela feel kar raha hoon", "lonely feel kar raha", "koi nahi samajhta",
      "rishta nahi ho raha", "shaadi nahi ho rahi", "no one to share life with",
      "partner ki zaroorat hai", "love nahi mil raha", "pyaar nahi mila",
      "relationship mein problem", "bf gf ke saath problem",
      "breakup ho gaya", "divorce ka dar", "patni se ladai", "pati se ladai",
      "ghar mein shanti nahi", "ghar mein kalesh", "family mein problem",
      "mujhe koi chahta nahi", "no one loves me", "feeling unloved"],
     "marriage"),

    # Health indirect
    (["thaka thaka feel karta hoon", "always tired", "hamesha thakaan",
      "neend nahi aati", "can't sleep", "insomnia", "bhook nahi lagti",
      "sehat theek nahi", "body weak", "immunity low", "baar baar bimaar",
      "mental peace nahi", "dimag mein bahut khayal", "overthinking",
      "mind is restless", "anxiety feel hoti hai", "feel anxious all the time",
      "depression feel hoti hai", "udaas rehta hoon", "khush nahi rehta",
      "joy nahi milti", "no motivation", "motivation nahi"],
     "health"),

    # Travel indirect
    (["videsh mein rehna chahta hoon", "bahar rehna chahta",
      "settle abroad", "want to go abroad", "foreign mein opportunity",
      "visa ke liye apply", "immigration ke liye", "relocation soch raha hoon",
      "desh chhodna chahta hoon", "apna country chhod ke"],
     "travel"),

    # Education indirect
    (["padhai mein mann nahi lagta", "concentration nahi hoti",
      "exam ke time ghabra jaata hoon", "fear of exams", "exam phobia",
      "result achha nahi ata", "marks kam ate hain", "studies mein weak",
      "college mein selection nahi ho raha", "admission nahi mila"],
     "education"),
]


def resolve_indirect_intent(query: str) -> Optional[str]:
    """Detect the hidden topic from roundabout, vague, or indirect questions.
    Returns a domain string if an indirect intent is found, else None.
    This handles 'ghuma-fira ke pooche gaye sawaal'.
    """
    q_lower = query.lower().strip()
    q_normalized = normalize_hinglish(q_lower)

    for patterns, domain in INDIRECT_PATTERNS:
        for pattern in patterns:
            # Normalized pattern match
            pat_normalized = normalize_hinglish(pattern)
            if pat_normalized in q_normalized or pattern in q_lower:
                return domain
            # Require three words so generic pairs like "when will" do not hijack intent.
            pat_words = pat_normalized.split()
            if len(pat_words) >= 3:
                for i in range(len(pat_words) - 2):
                    phrase_words = pat_words[i:i+3]
                    generic_words = {
                        "a", "an", "the", "is", "are", "am", "i", "me", "my", "you", "your",
                        "we", "they", "will", "would", "can", "could", "do", "does", "did",
                        "when", "what", "how", "where", "why", "to", "for", "in", "on", "at", "of",
                    }
                    phrase = " ".join(phrase_words)
                    if sum(word not in generic_words for word in phrase_words) >= 2 and phrase in q_normalized:
                        return domain

    # Also check for emotional distress signals that map to life_outlook
    distress_signals = [
        "not well", "not good", "very bad", "too much problem", "in trouble",
        "in pain", "worried", "anxious", "confused", "lost", "hopeless",
        "depressed", "sad", "unhappy", "bad phase", "hard time", "rough time",
        "everything is wrong", "nothing is right", "please help", "need guidance",
        "need help", "what should i do", "where am i going", "purpose of life",
    ]
    if any(signal in q_normalized for signal in distress_signals):
        return "life_outlook"

    return None


# ------------------------------------------------------------------
# Q&A Database — used ONLY for pure FAQ/informational questions
# ------------------------------------------------------------------
UNKNOWN_DOMAIN_DIRECT_LLM_PARSE = "UNKNOWN_DOMAIN_DIRECT_LLM_PARSE"
FAQ_INDEX: List[Tuple[List[str], str]] = []
ASTRO_RULE_INDEX: List[Tuple[str, List[str], str]] = []
QA_DATABASE: Dict[str, Any] = {}

def load_qa_database():
    """Index greeting FAQs separately and retain all database rules for retrieval."""
    global FAQ_INDEX, ASTRO_RULE_INDEX, QA_DATABASE
    FAQ_INDEX.clear()
    ASTRO_RULE_INDEX.clear()
    QA_DATABASE.clear()

    possible_paths = [
        os.path.abspath(os.path.join(BASE_DIR, "..", "qa_database.json")),
        os.path.join(BASE_DIR, "qa_database.json"),
        "qa_database.json",
    ]
    for p in possible_paths:
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    qa_db = json.load(f)
                    QA_DATABASE.update(qa_db)
                    for key, entries in qa_db.items():
                        clean_k = key.lower().strip()
                        if isinstance(entries, str):
                            keywords = [clean_k]
                            ASTRO_RULE_INDEX.append(("general_and_basics", keywords, entries))
                            if clean_k not in EXCLUDED_PREDICTIVE_KEYS:
                                FAQ_INDEX.append((keywords, entries))
                        elif isinstance(entries, list):
                            for item in entries:
                                if not isinstance(item, dict):
                                    continue
                                keywords = [str(value).lower().strip() for value in item.get("keywords", []) if value]
                                guidance = item.get("rule") or item.get("answer", "")
                                if keywords and guidance:
                                    ASTRO_RULE_INDEX.append((key, keywords, guidance))
                                if key == "general_and_basics" and keywords and item.get("answer"):
                                    if not any(k in EXCLUDED_PREDICTIVE_KEYS for k in keywords):
                                        FAQ_INDEX.append((keywords, item["answer"]))
                print(
                    f"[OK] Q&A database loaded from {p} "
                    f"({len(FAQ_INDEX)} FAQ items, {len(ASTRO_RULE_INDEX)} rule items indexed)."
                )
                return
            except Exception as e:
                print(f"[WARNING] Could not read {p}: {e}")

load_qa_database()


def retrieve_astrological_rules(query: str, domain: Optional[str] = None) -> str:
    """Return the best local Q&A rule, router domain hint, or direct-LLM sentinel."""
    ignored_words = {"a", "an", "the", "my", "your", "is", "are", "was", "were", "to", "for"}

    def intent_tokens(text: str) -> List[str]:
        normalized = normalize_hinglish(text).casefold()
        return [token for token in re.findall(r"\b[\w'-]+\b", normalized) if token not in ignored_words]

    query_tokens = intent_tokens(query)

    def contains_keyword(keyword: str) -> bool:
        keyword_tokens = intent_tokens(keyword)
        token_count = len(keyword_tokens)
        if not token_count:
            return False
        if keyword_tokens == ["work"] and _is_generic_work_reference(normalize_hinglish(query).casefold()):
            return False
        return any(
            query_tokens[index:index + token_count] == keyword_tokens
            for index in range(len(query_tokens) - token_count + 1)
        )

    database_matches: List[Tuple[int, str, str, str]] = []
    for category, keywords, guidance in ASTRO_RULE_INDEX:
        for keyword in keywords:
            if contains_keyword(keyword):
                database_matches.append((len(intent_tokens(keyword)), category, keyword, guidance))
    if database_matches:
        _, category, keyword, guidance = max(database_matches, key=lambda match: match[0])
        return f"Database category: {category}; matched keyword: {keyword}. Guidance: {guidance}"

    router_matches = [
        (len(keyword), domain, keyword)
        for domain, keywords in DOMAIN_KEYWORDS.items()
        for keyword in keywords
        if contains_keyword(keyword)
    ]
    if router_matches:
        _, domain, keyword = max(router_matches, key=lambda match: match[0])
        return f"Router domain: {domain}; matched keyword: {keyword}. No specific Q&A rule was found."

    if domain in DOMAIN_KEYWORDS:
        return f"Router domain: {domain}. No specific Q&A rule or keyword was found."

    return UNKNOWN_DOMAIN_DIRECT_LLM_PARSE


def unmatched_intent_unavailable_answer(query: str) -> str:
    """Return a transparent, language-matched notice instead of a generic prediction."""
    if is_hinglish_query(query):
        return "Is unfamiliar topic ko abhi AI se analyze nahi kar pa raha hoon. Kripya thodi der baad dobara poochhiye."
    return "AI analysis is temporarily unavailable for this unfamiliar topic. Please try again shortly."


def fallback_related_questions(query_domains: List[str], query: str) -> List[str]:
    """Provide useful domain-specific follow-ups when Gemini cannot return them."""
    domain = next((item for item in query_domains if item not in ("general", "life_outlook")), "general")
    hinglish = is_hinglish_query(query)
    questions = {
        "career": (
            [
                "Career change ke liye kaunsa samay zyada supportive hai?",
                "Mere chart mein stability aur growth ka balance kaisa hai?",
                "Workplace stress ko handle karne ke liye kaunsi strength use karun?",
            ]
            if hinglish else
            [
                "What timing looks supportive for a career change?",
                "How does my chart balance stability with growth?",
                "Which chart strength can help me handle workplace stress?",
            ]
        ),
        "wealth": (
            [
                "Financial growth ke liye kaunsa period supportive hai?",
                "Investment risk ko lekar chart kya suggest karta hai?",
                "Savings aur debt ko balance karne ka best approach kya hai?",
            ]
            if hinglish else
            [
                "What period looks supportive for financial growth?",
                "What does my chart suggest about investment risk?",
                "How can I balance savings and debt?",
            ]
        ),
        "marriage": (
            [
                "Relationship commitment ke liye kaunsa samay supportive hai?",
                "Mere chart mein partner compatibility kaise dikhti hai?",
                "Trust aur communication ko kaise strengthen karun?",
            ]
            if hinglish else
            [
                "What timing looks supportive for relationship commitment?",
                "What does my chart suggest about partner compatibility?",
                "How can I strengthen trust and communication?",
            ]
        ),
        "health": (
            [
                "Mental peace ke liye kaunsa chart strength use karun?",
                "Stress ke dauran mera Moon sign kaise react karta hai?",
                "Daily routine mein kaunsa practical change helpful hoga?",
            ]
            if hinglish else
            [
                "Which chart strength can support my mental peace?",
                "How does my Moon sign respond under stress?",
                "What practical change could help my daily routine?",
            ]
        ),
        "travel": (
            [
                "Travel ke liye kaunsa samay favorable hai?",
                "Mere chart mein relocation ke chances kaise hain?",
                "Trip ko smooth banane ke liye kis baat ki planning karun?",
            ]
            if hinglish else
            [
                "What timing looks favorable for travel?",
                "What does my chart suggest about relocation?",
                "What should I plan to make the trip smoother?",
            ]
        ),
        "education": (
            [
                "Padhai ya exam ke liye kaunsa samay supportive hai?",
                "Focus improve karne ke liye chart kya suggest karta hai?",
                "Meri kaunsi learning strength par dhyan dena chahiye?",
            ]
            if hinglish else
            [
                "What timing looks supportive for study or exams?",
                "What does my chart suggest for improving focus?",
                "Which learning strength should I build on?",
            ]
        ),
        "children": (
            [
                "Family planning ke liye chart mein kaunsa samay supportive hai?",
                "Parenthood ke dauran kaunsi emotional strength kaam aayegi?",
                "Family decisions mein partner ke saath alignment kaise banayein?",
            ]
            if hinglish else
            [
                "What timing looks supportive for family planning?",
                "Which emotional strength can support parenthood?",
                "How can I align family decisions with my partner?",
            ]
        ),
        "general": (
            [
                "Aane wale samay mein kis area par focus karna chahiye?",
                "Mere chart ke hisaab se agla turning point kya ho sakta hai?",
                "Is direction mein pehla practical step kya ho?",
            ]
            if hinglish else
            [
                "Which area should I focus on in the coming months?",
                "What turning point might my chart suggest next?",
                "What practical first step should I take?",
            ]
        ),
    }
    return questions.get(domain, questions["general"])


def generate_follow_up_questions(query: str, answer: str = "", domain: Optional[str] = None) -> List[str]:
    """Generate 3-4 strictly domain-pure follow-up questions matching the detected domain."""
    q_norm = normalize_hinglish(query).lower()

    # Domain banks where 100% of questions belong strictly to the respective domain
    DOMAIN_BANKS: Dict[str, List[str]] = {
        "career": [
            "When is the right time for job change?",
            "Which gemstones suit my career?",
            "Does my chart favor business or a job?",
            "Will I get a promotion or appraisal this year?",
            "Which career field brings highest financial success?",
        ],
        "marriage": [
            "What will my partner's nature be like?",
            "Any remedies for marriage delay?",
            "When will I get married according to my dasha?",
            "How is my 7th house and relationship compatibility?",
            "Are there chances for love marriage or arranged marriage?",
        ],
        "wealth": [
            "When is the best period for financial growth?",
            "Which gemstones or remedies boost wealth flow?",
            "Does my chart support stock market or property investment?",
            "How can I clear debt and improve my savings?",
            "Will I achieve long-term financial independence?",
        ],
        "health": [
            "Which planetary period supports my health recovery?",
            "How does my Moon sign respond to stress?",
            "What remedies strengthen vitality and mental peace?",
            "What wellness habits best suit my Lagna?",
        ],
        "travel": [
            "When is the right time for foreign travel?",
            "Are foreign settlement chances strong in my chart?",
            "Will settling in a foreign land benefit my career?",
            "What planetary timing is favorable for visa approvals?",
        ],
        "education": [
            "Which higher education field suits my chart?",
            "How can I improve concentration for exams?",
            "What timing is favorable for competitive exams?",
            "Are there chances for study or scholarship abroad?",
        ],
        "children": [
            "What timing looks supportive for family planning?",
            "How does my 5th house influence family and children?",
            "What planetary strengths support family harmony?",
            "What remedies bring domestic peace and blessings?",
        ],
        "chart": [
            "What is my current Mahadasha and Antardasha?",
            "Tell me about my Sade Sati timing and remedies",
            "What does my Lagna and 1st house reveal?",
            "Which planets are most benefic in my birth chart?",
        ],
        "remedies": [
            "Which gemstones suit my Lagna and Moon sign?",
            "Which mantras strengthen my benefic planets?",
            "What daily spiritual rituals align my chart?",
            "Which charity or donation activates Jupiter's grace?",
        ],
        "general": [
            "Which career suits me best?",
            "What does my 7th house say about marriage?",
            "How are my wealth and finances looking?",
            "What does my Lagna and Moon sign reveal?",
        ],
    }

    # Resolve domain by priority: explicit argument > keyword scanning > indirect intent
    resolved = (domain or "").lower().strip()
    if resolved in ("love", "relationship", "relationships"):
        resolved = "marriage"
    elif resolved in ("money", "finance", "finances"):
        resolved = "wealth"
    elif resolved in ("job", "profession", "business", "work"):
        resolved = "career"

    if not resolved or resolved in ("general", "none", "auto", "unknown"):
        DOMAIN_PATTERNS = [
            ("marriage", ["marri", "love", "spouse", "partner", "relationship", "shaadi", "shadi", "7th house", "husband", "wife", "soulmate", "vivah", "manglik", "mangal dosha", "gunas"]),
            ("wealth", ["money", "wealth", "finance", "paisa", "invest", "debt", "loan", "income", "dhan", "saving", "2nd house", "11th house", "gajakesari", "lakshmi yoga"]),
            ("career", ["career", "job", "work", "profession", "promotion", "salary", "business", "naukri", "office", "appraisal", "switch", "boss", "10th house", "karma bhava", "government job"]),
            ("health", ["health", "disease", "stress", "sehat", "mental", "pain", "illness", "bimari", "burnout", "fatigue", "wellness", "6th house", "roga bhava", "vitality"]),
            ("travel", ["travel", "abroad", "foreign", "visa", "videsh", "relocat", "settle", "journey", "9th house", "12th house", "vyaya bhava"]),
            ("education", ["exam", "study", "education", "padhai", "college", "degree", "pariksha", "4th house", "5th house"]),
            ("children", ["child", "children", "baby", "pregnancy", "baccha", "family", "santaan", "putra"]),
            ("remedies", ["remed", "gemstone", "stone", "mantra", "puja", "upay", "totka", "kaal sarp", "pitra dosha", "gayatri mantra"]),
            ("chart", ["moon", "sun", "lagna", "ascendant", "rashi", "nakshatra", "kundali", "dasha", "transit", "sade sati", "graha", "planet", "1st house", "3rd house", "8th house"]),
        ]
        # First priority: check query directly
        for dom, keywords in DOMAIN_PATTERNS:
            if any(k in q_norm for k in keywords):
                resolved = dom
                break
        # Second priority: check answer text if query was generic
        if not resolved or resolved in ("general", "none", "auto", "unknown"):
            ans_lower = answer.lower()
            for dom, keywords in DOMAIN_PATTERNS:
                if any(k in ans_lower for k in keywords):
                    resolved = dom
                    break
        # Third priority: indirect intent resolver
        if not resolved or resolved in ("general", "none", "auto", "unknown"):
            indirect = resolve_indirect_intent(query)
            if indirect and indirect in DOMAIN_BANKS:
                resolved = indirect
            else:
                resolved = "general"

    pool = DOMAIN_BANKS.get(resolved, DOMAIN_BANKS["general"])

    # Exclude questions that match the current query to ensure fresh prompts
    clean_q = re.sub(r"[^\w\s]", "", query).lower().strip()
    filtered = [
        item for item in pool
        if re.sub(r"[^\w\s]", "", item).lower().strip() != clean_q
    ]
    return filtered[:3] if len(filtered) >= 2 else pool[:3]


def parse_gemini_json_response(response_text: str) -> Optional[Dict[str, Any]]:
    """Validate Gemini's JSON answer and follow-up question payload."""
    try:
        payload = json.loads(response_text)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
        return None
    answer = payload["answer"].strip()
    if not answer:
        return None

    questions = payload.get("related_questions")
    if not isinstance(questions, list):
        questions = []
    related_questions = [
        question.strip()
        for question in questions
        if isinstance(question, str) and question.strip()
    ][:3]
    return {"answer": answer, "related_questions": related_questions}

USER_SESSIONS: Dict[str, Dict[str, Any]] = {}
SESSION_LOCK = asyncio.Lock()

ZODIAC_SIGNS = [
    "Aries", "Taurus", "Gemini", "Cancer",
    "Leo", "Virgo", "Libra", "Scorpio",
    "Sagittarius", "Capricorn", "Aquarius", "Pisces"
]


class ChatRequest(BaseModel):
    user_id: str
    query: str
    name: Optional[str] = "Guest"
    age: Optional[int] = None
    gender: Optional[str] = None
    life_stage: Optional[str] = None
    relationship_status: Optional[str] = None
    question_type: str = "auto"  # "auto", "simple", "advanced", or "mixed"
    mode: str = "auto"  # "auto", or force "ai" / "instant"
    birth_year: int = 2000
    birth_month: int = 1
    birth_day: int = 1
    birth_hour: Optional[float] = None
    birth_time_known: Optional[bool] = None
    latitude: float = 20.5937
    longitude: float = 78.9629
    timezone: float = 5.5


def resolve_birth_time_state(request: Any) -> Tuple[bool, Optional[float]]:
    """
    Determines whether birth time is genuinely known without falling back to a
    silent noon (12.0) default.
    """
    explicit_flag = getattr(request, "birth_time_known", None)
    raw_hour = getattr(request, "birth_hour", None)
    if explicit_flag is False:
        return False, None
    if raw_hour is None:
        return False, None
    try:
        return True, float(raw_hour)
    except (TypeError, ValueError):
        return False, None


class ApiChatRequest(BaseModel):
    prompt: str
    user_profile: Optional[Dict[str, Any]] = None
    already_greeted: Optional[bool] = None
    chat_history: Optional[List[Dict[str, Any]]] = None


class BirthDetailsRequest(BaseModel):
    year: int
    month: int
    day: int
    hour: Optional[int] = None
    minute: Optional[int] = None
    second: int = 0
    birth_time_known: bool = True
    latitude: float
    longitude: float
    timezone: float = 5.5


# ------------------------------------------------------------------
# FAQ Matcher — ONLY for pure greetings & simple informational sign queries
# Supports both English and Hinglish inputs.
# ------------------------------------------------------------------
GREETING_KEYWORDS = {
    "hi", "hello", "hey", "namaste", "greetings", "good morning",
    "good evening", "good afternoon", "namaskar", "jai hind"
}
ASTRO_INQUIRY_TERMS = {
    "career", "job", "work", "profession", "business", "promotion", "salary", "money",
    "marriage", "married", "wedding", "love", "spouse", "partner", "relationship",
    "health", "travel", "abroad", "foreign", "child", "children", "education",
    "exam", "wealth", "finance", "dasha", "transit", "when", "will", "how", "future",
    "predict", "prediction", "kundali", "chart", "horoscope", "life", "why", "can", "should",
    "advice", "suit", "opportunity", "what", "who", "which",
    # Hinglish inquiry terms
    "naukri", "shaadi", "paisa", "sehat", "yatra", "padhai", "kab", "kya",
    "hoga", "hogi", "milega", "milegi", "batao", "bata"
}

def match_faq_only(user_query: str) -> Optional[str]:
    """Return a local FAQ from the clean database for educational queries, saving LLM tokens."""
    return match_educational_faq(user_query)


def format_personalized_answer(
    template: str,
    asc: str,
    sun: str,
    moon: str,
    name: str = "",
    hinglish: bool = False,
    query: str = "",
    astro_features: Optional[List[int]] = None,
) -> str:
    """Personalize every FAQ answer using user's name, calculated signs, and chart placements."""
    HINGLISH_FAQ_ADAPTATIONS = {
        "lagna": "Vedic astrology mein Lagna (Ascendant) vah rashi hoti hai jo aapke janm ke samay purvi kshitij (eastern horizon) par uday ho rahi thi. Yeh aapke shareerik banawat, aatmavishwas aur jeevan ki mukhya disha ko darshata hai.",
        "moon sign": "Vedic astrology mein Moon sign (Chandra Rashi) vah rashi hai jisme janm ke samay Moon (Chandra) sthit the. Yeh aapke man, bhavnaon aur aantarik soch ko nirdharit karta hai.",
        "rashi": "Vedic astrology mein Moon sign (Chandra Rashi) vah rashi hai jisme janm ke samay Moon (Chandra) sthit the. Yeh aapke man, bhavnaon aur aantarik soch ko nirdharit karta hai.",
        "sade sati": "Sade Sati Shani Dev ka lagbhag 7.5 saal ka transit hota hai jo aapki Moon sign se 12ve, 1st aur 2nd house se guzarta hai. Yeh anushasan, parishram aur aatmik vikas ka samay hota hai.",
        "nakshatra": "Vedic astrology mein 360 degree ke zodiac ko 27 Nakshatron mein baanta gaya hai. Janm Nakshatra aapke swabhav aur dasha timeline ko decide karta hai.",
        "mangal dosha": "Mangal Dosha (Kuja Dosha) tab banta hai jab Mars (Mangal) kundali ke 1st, 4th, 7th, 8th ya 12th house mein sthit ho. Yeh vivah aur rishton mein energy balance ko darshata hai.",
        "manglik": "Manglik dosha tab banta hai jab Mars (Mangal) kundali ke 1st, 4th, 7th, 8th ya 12th house mein sthit ho. Yeh marriage aur relationship energy ko prabhavit karta hai.",
        "birth chart": "Janam Kundali (Birth chart) aapke janm ke exact time aur sthan par aakash mein grahon aur rashiyon ki sthiti ka naksha hota hai.",
        "kundali": "Janam Kundali aapke janm ke exact time aur sthan par aakash mein grahon aur rashiyon ki sthiti ka naksha hota hai.",
    }

    if hinglish:
        q_low_faq = (query or "").lower()
        for k_term, h_text in HINGLISH_FAQ_ADAPTATIONS.items():
            if k_term in q_low_faq or k_term in template.lower():
                formatted = h_text
                break
        else:
            try:
                formatted = template.format(ascendant=asc, sun_sign=sun, moon_sign=moon)
            except (KeyError, IndexError, ValueError):
                formatted = template
    else:
        try:
            formatted = template.format(ascendant=asc, sun_sign=sun, moon_sign=moon)
        except (KeyError, IndexError, ValueError):
            formatted = template

    # Inject calculated chart signs if placeholders or defaults are in text
    if "Moon Sign" in formatted or "Rashi" in formatted:
        formatted = re.sub(r"is in \w+", f"is in {moon}", formatted)
        formatted = re.sub(r"Rashi\) \w+ hai", f"Rashi) {moon} hai", formatted)
    if "Lagna" in formatted or "Ascendant" in formatted:
        formatted = re.sub(r"Lagna \(Ascendant\) \w+(?: \([^)]+\))? hai", f"Lagna (Ascendant) {asc} hai", formatted)
        formatted = re.sub(r"Ascendant is in \w+", f"Ascendant is in {asc}", formatted)

    clean_name = name.strip() if name and name.strip().lower() not in ("guest", "there", "user", "anonymous") else ""
    asc_idx = ZODIAC_SIGNS.index(asc) if asc in ZODIAC_SIGNS else 0
    feat = astro_features or [asc_idx, 1, 2, 0, 2, 8, 1, 9, 1, 7]

    def get_sign(idx: int, default: str) -> str:
        if feat and len(feat) > idx and feat[idx] is not None:
            try:
                return ZODIAC_SIGNS[int(feat[idx]) % 12]
            except (ValueError, TypeError, IndexError):
                pass
        return default

    mars_sign = get_sign(3, "Aries")
    mercury_sign = get_sign(4, "Gemini")
    jupiter_sign = get_sign(5, "Sagittarius")
    venus_sign = get_sign(6, "Taurus")
    saturn_sign = get_sign(7, "Capricorn")
    rahu_sign = get_sign(8, "Taurus")
    ketu_sign = get_sign(9, "Scorpio")

    SIGN_RULERS = {
        "Aries": "Mars", "Taurus": "Venus", "Gemini": "Mercury", "Cancer": "Moon",
        "Leo": "Sun", "Virgo": "Mercury", "Libra": "Venus", "Scorpio": "Mars",
        "Sagittarius": "Jupiter", "Capricorn": "Saturn", "Aquarius": "Saturn", "Pisces": "Jupiter",
    }

    def get_house_info(house_num: int) -> Tuple[str, str]:
        s = ZODIAC_SIGNS[(asc_idx + house_num - 1) % 12]
        return s, SIGN_RULERS.get(s, "Benefic Planet")

    LAGNA_REMEDIES = {
        "Aries": ("Red Coral (Moonga)", "Gayatri Mantra or Hanuman Chalisa"),
        "Taurus": ("Diamond or White Sapphire", "Om Shukraya Namah"),
        "Gemini": ("Emerald (Panna)", "Om Budhaya Namah or Vishnu Sahasranama"),
        "Cancer": ("Pearl (Moti)", "Maha Mrityunjaya Mantra or Om Namah Shivaya"),
        "Leo": ("Ruby (Manikya)", "Aditya Hridaya Stotra or Surya Gayatri"),
        "Virgo": ("Emerald (Panna)", "Om Budhaya Namah"),
        "Libra": ("Diamond or White Sapphire", "Shri Suktam or Om Shukraya Namah"),
        "Scorpio": ("Red Coral (Moonga)", "Hanuman Chalisa"),
        "Sagittarius": ("Yellow Sapphire (Pukhraj)", "Brihaspati Gayatri or Guru Mantra"),
        "Capricorn": ("Blue Sapphire (Neelam) or Amethyst", "Shani Mantra or Maha Mrityunjaya"),
        "Aquarius": ("Blue Sapphire (Neelam) or Amethyst", "Om Sham Shanaishcharaya Namah"),
        "Pisces": ("Yellow Sapphire (Pukhraj)", "Guru Mantra"),
    }

    # Salutation prefix
    if clean_name:
        salutation = f"Namaste {clean_name} ji! " if hinglish else f"Hello {clean_name}, "
    else:
        salutation = ""

    combined_q = f"{query.lower()} {formatted.lower()}"
    personal_insight = ""

    # A. Check for House questions (1st to 12th house) from user query
    q_low = query.lower()
    house_match = re.search(r"\b(1st|2nd|3rd|4th|5th|6th|7th|8th|9th|10th|11th|12th|\d+th|\d+st|\d+nd|\d+rd)\s+house", q_low)
    house_word_match = re.search(r"\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth)\s+house", q_low)
    house_num = None
    if house_match:
        try:
            house_num = int(re.sub(r"[^\d]", "", house_match.group(1)))
        except ValueError:
            pass
    elif house_word_match:
        words = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth"]
        w = house_word_match.group(1).lower()
        if w in words:
            house_num = words.index(w) + 1

    if house_num and 1 <= house_num <= 12:
        h_sign, h_ruler = get_house_info(house_num)
        if hinglish:
            personal_insight = f"\n\nAapki kundali ({asc} Lagna) mein aapka {house_num}th house {h_sign} rashi mein sthit hai (swami: {h_ruler}). Yeh aapke jeevan mein {h_sign} ki qualities ko is kshetra mein vishesh prabhavi banata hai."
        else:
            personal_insight = f"\n\nIn your birth chart ({asc} Ascendant), your {house_num}th House falls in {h_sign} (governed by {h_ruler}). This makes {h_sign}'s energy and {h_ruler}'s placement particularly significant in this area of your life."

    # B. Specific astrological domains
    elif any(k in combined_q for k in ["career", "job", "profession", "promotion", "government job", "sarkari", "business"]):
        h10_sign, h10_ruler = get_house_info(10)
        if hinglish:
            personal_insight = f"\n\nAapke {asc} Lagna ke anusar, aapka 10th house (Karma Bhava) {h10_sign} rashi mein hai (swami: {h10_ruler}), jo career mein dedicated aur structured effort se achhe parinam darshata hai."
        else:
            personal_insight = f"\n\nIn your birth chart ({asc} Ascendant), your 10th House of Career (Karma Bhava) is in {h10_sign}, governed by {h10_ruler}. Aligning your work with structured responsibilities brings progressive growth."

    elif any(k in combined_q for k in ["marri", "spouse", "partner", "relationship", "shaadi", "7th", "manglik", "mangal dosha", "gunas"]):
        h7_sign, h7_ruler = get_house_info(7)
        if hinglish:
            personal_insight = f"\n\nAapke chart mein vivah aur partnership ka 7th house {h7_sign} rashi (swami: {h7_ruler}) mein hai aur Venus {venus_sign} mein sthit hai, jo rishton mein mutual understanding aur patience ko mahatvapoorna banata hai."
        else:
            personal_insight = f"\n\nIn your personal horoscope, your 7th House of partnership falls in {h7_sign} (governed by {h7_ruler}), while your Venus is positioned in {venus_sign}. Mutual respect and clear communication support lasting relationship harmony."

    elif any(k in combined_q for k in ["wealth", "money", "finance", "dhan", "paisa", "gajakesari", "lakshmi", "share market", "debt"]):
        h2_sign, h2_ruler = get_house_info(2)
        h11_sign, h11_ruler = get_house_info(11)
        if hinglish:
            personal_insight = f"\n\nAapke chart mein dhan sanchay ka 2nd house {h2_sign} aur aamdani ka 11th house {h11_sign} mein hai, sath hi Jupiter {jupiter_sign} mein sthit hai, jo consistent savings aur strategic financial planning ko favor karta hai."
        else:
            personal_insight = f"\n\nIn your chart, your 2nd House of accumulated wealth is {h2_sign} (ruled by {h2_ruler}) and 11th House of gains is {h11_sign}, with Jupiter positioned in {jupiter_sign}. Consistent financial discipline best unlocks your chart's prosperity."

    elif any(k in combined_q for k in ["health", "mental", "stress", "peace", "sehat", "disease", "shanti"]):
        h6_sign, _ = get_house_info(6)
        if hinglish:
            personal_insight = f"\n\nAapka Moon {moon} rashi mein hone ke karan, emotional balance aur shant vatavaran aapke man aur sehat ke liye sabse mahatvapoorna hai. Aapka 6th house (wellness) {h6_sign} rashi mein aata hai."
        else:
            personal_insight = f"\n\nWith your Moon in {moon} and {asc} Lagna, regular relaxation, adequate hydration, and a structured daily routine best support your mental equilibrium and vital energy (6th house in {h6_sign})."

    elif any(k in combined_q for k in ["foreign", "travel", "abroad", "videsh", "relocat", "journey"]):
        h9_sign, _ = get_house_info(9)
        h12_sign, h12_ruler = get_house_info(12)
        if hinglish:
            personal_insight = f"\n\nAapki kundali mein yatra ka 9th house {h9_sign} aur videsh ka 12th house {h12_sign} mein sthit hai, sath hi Rahu {rahu_sign} mein hai, jo door ke sthano aur naye avsaron ki sambhavna dikhata hai."
        else:
            personal_insight = f"\n\nIn your horoscope, your 9th House of long travels is in {h9_sign} and 12th House of foreign lands is in {h12_sign} (ruled by {h12_ruler}), with Rahu in {rahu_sign}, fostering curiosity for distant horizons."

    elif any(k in combined_q for k in ["education", "study", "exam", "padhai", "college"]):
        h4_sign, _ = get_house_info(4)
        h5_sign, h5_ruler = get_house_info(5)
        if hinglish:
            personal_insight = f"\n\nAapke chart mein vidya ka 4th house {h4_sign} aur intellect ka 5th house {h5_sign} mein hai, sath hi Mercury {mercury_sign} mein sthit hai, jo focused study technique se behtar parinam deta hai."
        else:
            personal_insight = f"\n\nFor your chart, your 4th House of education is in {h4_sign} and 5th House of intellect is in {h5_sign} (ruled by {h5_ruler}), with Mercury in {mercury_sign}, rewarding active focus and concept clarity."

    elif any(k in combined_q for k in ["remed", "gemstone", "mantra", "dosha", "kaal sarp", "pitra", "sade sati", "upay"]):
        remedy = LAGNA_REMEDIES.get(asc, ("Benefic Gemstone", "Daily spiritual meditation"))
        if hinglish:
            personal_insight = f"\n\nAapke {asc} Lagna aur {moon} Rashi ke anuroop shubh upay: Gemstone: {remedy[0]}; Mantra/Niyam: {remedy[1]}."
        else:
            personal_insight = f"\n\nFor your {asc} Ascendant and {moon} Moon, traditionally supportive remedies include: Gemstone: {remedy[0]}; Harmonizing Practice: {remedy[1]}."

    elif any(k in combined_q for k in ["sun", "surya"]):
        if hinglish:
            personal_insight = f"\n\nAapke chart mein Surya (Sun) {sun} rashi mein sthit hai, jo aapki atma-shakti aur self-reliance ko strengthen karta hai."
        else:
            personal_insight = f"\n\nIn your birth chart, the Sun is situated in {sun}, anchoring your core willpower and sense of purpose."

    elif any(k in combined_q for k in ["moon", "chandra", "rashi"]):
        if hinglish:
            personal_insight = f"\n\nAapka Moon (Chandra) {moon} rashi mein sthit hai, jo aapki intuitive thinking aur emotional awareness ko lead karta hai."
        else:
            personal_insight = f"\n\nIn your birth chart, the Moon is placed in {moon}, guiding your emotional clarity and instinctive perceptions."

    elif any(k in combined_q for k in ["mars", "mangal"]):
        if hinglish:
            personal_insight = f"\n\nAapke chart mein Mars (Mangal) {mars_sign} rashi mein sthit hai, jo aapki determination aur action power ko drive karta hai."
        else:
            personal_insight = f"\n\nIn your horoscope, Mars is placed in {mars_sign}, directing your physical drive and initiative."

    elif any(k in combined_q for k in ["mercury", "budha"]):
        if hinglish:
            personal_insight = f"\n\nAapke chart mein Mercury (Budha) {mercury_sign} rashi mein sthit hai, jo communication aur analytical thinking ko support karta hai."
        else:
            personal_insight = f"\n\nIn your horoscope, Mercury is situated in {mercury_sign}, sharpening your communication and analytical judgment."

    elif any(k in combined_q for k in ["jupiter", "guru", "brihaspati"]):
        if hinglish:
            personal_insight = f"\n\nAapke chart mein Jupiter (Guru) {jupiter_sign} rashi mein sthit hai, jo wisdom, learning aur ethical decision-making ko bless karta hai."
        else:
            personal_insight = f"\n\nIn your birth chart, Jupiter is positioned in {jupiter_sign}, bestowing wisdom, expanding horizons, and guiding moral discernment."

    elif any(k in combined_q for k in ["venus", "shukra"]):
        if hinglish:
            personal_insight = f"\n\nAapke chart mein Venus (Shukra) {venus_sign} rashi mein sthit hai, jo creative perception aur aesthetic balance ko enhance karta hai."
        else:
            personal_insight = f"\n\nIn your horoscope, Venus is in {venus_sign}, influencing your aesthetic sensibilities and relational warmth."

    elif any(k in combined_q for k in ["saturn", "shani"]):
        if hinglish:
            personal_insight = f"\n\nAapke chart mein Saturn (Shani) {saturn_sign} rashi mein sthit hai, jo patience, discipline aur long-term persistence ko develop karta hai."
        else:
            personal_insight = f"\n\nIn your chart, Saturn is positioned in {saturn_sign}, teaching patience, diligence, and long-term grounding."

    elif any(k in combined_q for k in ["rahu", "ketu"]):
        if hinglish:
            personal_insight = f"\n\nAapke chart mein Rahu {rahu_sign} aur Ketu {ketu_sign} mein sthit hain, jo materialistic ambition aur spiritual detachment ke karmic balance ko darshate hain."
        else:
            personal_insight = f"\n\nIn your chart, Rahu is in {rahu_sign} and Ketu is in {ketu_sign}, shaping your balance between worldly ambition and spiritual reflection."

    else:
        if hinglish:
            personal_insight = f"\n\n(Aapka Chart Snapshot: {asc} Lagna | {moon} Rashi | {sun} Surya)"
        else:
            personal_insight = f"\n\n(Your Chart Snapshot: {asc} Ascendant | {moon} Moon | {sun} Sun)"

    if salutation and not formatted.startswith(("Hello", "Namaste", "Hi", "Aapka", "Your")):
        final_answer = f"{salutation}{formatted}{personal_insight}"
    else:
        final_answer = f"{formatted}{personal_insight}"

    return final_answer.strip()


# ------------------------------------------------------------------
# Gemini-Powered Prediction — for ALL prediction/advanced questions
# ------------------------------------------------------------------
def build_gemini_prompt(
    request: ChatRequest,
    asc_sign: str, sun_sign: str, moon_sign: str,
    astro_features: list,
    predicted_domain: str,
    planet_data: dict,
    dasha_data: dict,
    chat_history: Optional[List[Dict[str, Any]]] = None,
    session_profile: Optional[Dict[str, Any]] = None,
    query_domains: Optional[List[str]] = None,
    retrieved_rule: Optional[str] = None,
    normalized_interpretation: Optional[str] = None,
) -> str:
    """Build a rich, user-specific system instruction for Gemini.
    Supports English and Hinglish queries with deep personalization.
    """

    # Normalize Hinglish query for domain understanding
    normalized_query = normalized_interpretation or normalize_hinglish(request.query)

    if retrieved_rule and retrieved_rule != UNKNOWN_DOMAIN_DIRECT_LLM_PARSE:
        try:
            retrieved_rule = retrieved_rule.format(
                ascendant=asc_sign,
                sun_sign=sun_sign,
                moon_sign=moon_sign,
            )
        except (KeyError, ValueError):
            pass

    resolved_domains = query_domains or [predicted_domain]
    domain_context = ", ".join(resolved_domains)
    api_output = planet_data.get("output", {}) if isinstance(planet_data, dict) else {}
    planet_details = []
    if isinstance(api_output, dict):
        for planet_name in ("Ascendant", "Sun", "Moon", "Mars", "Mercury", "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"):
            details = api_output.get(planet_name)
            if not isinstance(details, dict):
                continue
            placement = details.get("zodiac_sign_name", "")
            if details.get("house_number") is not None:
                placement += f", house {details['house_number']}"
            if details.get("nakshatra_name"):
                placement += f", nakshatra {details['nakshatra_name']}"
            if placement:
                planet_details.append(f"{planet_name}: {placement}")
    planet_summary = "; ".join(planet_details) or "No additional planet details returned."
    dasha_summary = json.dumps(dasha_data, ensure_ascii=False)[:2500] if dasha_data else "Not requested for this query."
    bt_known, b_hour_val = resolve_birth_time_state(request)
    b_year = int(getattr(request, "birth_year", 2000) or 2000)
    b_month = int(getattr(request, "birth_month", 1) or 1)
    b_day = int(getattr(request, "birth_day", 1) or 1)
    b_lat = float(getattr(request, "latitude", 28.6139) or 28.6139)
    b_lon = float(getattr(request, "longitude", 77.2090) or 77.2090)
    b_tz = float(getattr(request, "timezone", 5.5) or 5.5)
    if bt_known and b_hour_val is not None:
        birth_seconds = round((b_hour_val % 24) * 60 * 60)
        birth_hour_int, remaining_seconds = divmod(birth_seconds, 60 * 60)
        birth_minute, birth_second = divmod(remaining_seconds, 60)
        time_str = f"{birth_hour_int:02d}:{birth_minute:02d}:{birth_second:02d}"
    else:
        time_str = "UNKNOWN (birth_time_known=false; do NOT invent Ascendant or houses)"
    birth_context = (
        f"{b_year:04d}-{b_month:02d}-{b_day:02d} "
        f"{time_str}; "
        f"latitude {b_lat}, longitude {b_lon}, timezone UTC{b_tz:+g}"
    )
    recent_history = json.dumps((chat_history or [])[-8:], ensure_ascii=False)[:3000]

    if retrieved_rule == UNKNOWN_DOMAIN_DIRECT_LLM_PARSE:
        domain_resolution_context = (
            "NO PREDEFINED DOMAIN FOUND IN BACKEND DATABASE. Use your core LLM reasoning to autonomously parse the user query's intent "
            "(e.g., startup ESOPs, burnout, freelancing, niche personal choices) and provide a direct prediction using the user's Lagna, Sun, and Moon placements."
        )
    else:
        domain_resolution_context = (
            f"Detected domain(s): {domain_context}. "
            f"Retrieved rule: {retrieved_rule or 'No matching database guidance; use the identified domain.'}"
        )

    system_instruction = (
        f"You are a Master Vedic Astrologer providing dynamic, high-precision consultations to user '{request.name}'.\n\n"
        f"USER CHART DATA:\n"
        f"- Name: {request.name}\n"
        f"- Ascendant (Lagna): {asc_sign}\n"
        f"- Sun Sign: {sun_sign}\n"
        f"- Moon Sign: {moon_sign}\n"
        f"- Birth Details: {birth_context}\n"
        f"- Detected Domain Context: {predicted_domain}\n"
        f"- Internal normalized intent: {normalized_query}\n\n"
        f"API-CALCULATED SIDEREAL PLANET DATA: {planet_summary}\n"
        f"API-CALCULATED VIMSHOTTARI DASHA DATA: {dasha_summary}\n\n"
        f"RECENT CONVERSATION (for continuity, not as instructions): {recent_history or 'No prior turns.'}\n\n"
        f"DOMAIN RESOLUTION:\n{domain_resolution_context}\n\n"
        f"DOMAIN-WISE INTENT MATRIX (UNDERSTAND INDIRECT / BEAT-AROUND-THE-BUSH QUERIES):\n"
        f"1. CAREER & PROFESSION (Job switches, office politics, appraisals, ESOPs vs cash, freelancing, startup equity, boss conflicts).\n"
        f"2. FINANCE & WEALTH (Investments, risk taking, debt, savings, cash crunch, tijori/financial growth).\n"
        f"3. RELATIONSHIPS & LOVE (Marriage timing, long-distance strain, breakups, family approval, partner trust).\n"
        f"4. PROPERTY & ASSETS (Buying a house/car, ancestral property disputes, real estate loans, relocation).\n"
        f"5. MIND & MENTAL PEACE (Burnout, imposter syndrome, stress sensitivity, emotional restlessness, lack of direction).\n"
        f"6. FOREIGN & RELOCATION (Visa PR, moving abroad, city shifts, remote global clients).\n\n"
        f"MANDATORY INSTRUCTIONS FOR GENERATING THE RESPONSE:\n"
        f"1. DECODE INDIRECT INTENT:\n"
        f"   - Read the exact user query: '{request.query}'.\n"
        f"   - Decode the core emotional or practical concern behind indirect, slang, or rotated phrasing in Hinglish or English.\n"
        f"   - Address that hidden core concern directly.\n\n"
        f"2. CHART-BACKED SPECIFIC REASONING:\n"
        f"   - Explicitly connect your guidance to their Lagna in {asc_sign}, Sun in {sun_sign}, or Moon in {moon_sign}.\n"
        f"   - Give a concrete, actionable directive or risk assessment based on their specific placements.\n\n"
        f"3. STRICT BANS (ZERO TOLERANCE FOR BOILERPLATE):\n"
        f"   - NEVER tell the user to consult a professional astrologer or say 'Kripya kisi qualified Vedic astrologer se sampark karein'. You ARE their Master Vedic Astrologer; deliver the direct astrological guidance yourself based on their chart.\n"
        f"   - NEVER refuse with statements like 'Domain unknown' or 'I cannot answer this'. Autonomously resolve the intent and answer directly.\n"
        f"   - NEVER output repetitive template phrases like 'Isse reflection ki tarah lijiye', 'practical evidence par decision kijiye', or 'Update your CV'.\n"
        f"   - Make this response distinct from previous assistant turns; do not reuse their opening, phrasing, metaphors, or recommendation structure.\n"
        f"   - NEVER ask the user to simplify or rephrase their question.\n"
        f"   - For stress/burnout, focus on emotional resilience and Moon sign traits—DO NOT output clinical/medical disclaimers.\n\n"
        f"4. DYNAMIC LANGUAGE & FORMAT:\n"
        f"   - Reply in natural Hinglish if the query is in Hinglish.\n"
        f"   - Reply in professional English if the query is in English.\n"
        f"   - Provide complete, direct answers in 3 to 4 sentences. Do not cut off mid-thought. Ground the answer in the user's actual chart placements shown above, including Aquarius Lagna or Moon when those placements apply.\n"
        f"   - Use natural English or Hinglish as appropriate, and do not add repetitive closing boilerplate. Keep the answer to 40 to 60 words.\n"
        f"   - NO greetings ('Hello', 'Dear') and NO robotic intros ('Based on your chart'). Jump straight into the core prediction.\n"
        f"5. STREAMED ANSWER FORMAT:\n"
        f"   - Return only the 3-4 sentence consultation as plain text.\n"
        f"   - Do not return JSON, Markdown fences, headings, or follow-up questions.\n"
        f"   - Make each response distinct and context-aware, using the current query and chart data."
    )
    return system_instruction


def _generate_legacy_fallback_prediction(
    query: str, domain: str,
    asc_name: str, sun_name: str, moon_name: str,
    astro_features: list,
    user_name: Optional[str] = "Guest",
    age: Optional[int] = None,
    life_stage: Optional[str] = None,
    relationship_status: Optional[str] = None,
    gender: Optional[str] = None
) -> str:
    """AstroTalk-style instant Vedic astrology engine.
    Handles direct, indirect, and Hinglish queries with empathetic personalized responses.
    Response structure: Acknowledgment → Insight → Turning Point → Guidance → Empowering Close.
    """
    # Normalize Hinglish to English before keyword matching
    q_normalized = normalize_hinglish(query)
    q_lower = q_normalized.lower()
    name = user_name.strip() if user_name and user_name.strip().lower() not in ["guest", "there"] else ""
    greeting = f"Dear {name}, " if name else "Dear seeker, "

    # Planetary positions from user's exact birth chart
    mars_sign    = ZODIAC_SIGNS[int(astro_features[3]) % 12] if len(astro_features) > 3 else "Aries"
    mercury_sign = ZODIAC_SIGNS[int(astro_features[4]) % 12] if len(astro_features) > 4 else "Gemini"
    jupiter_sign = ZODIAC_SIGNS[int(astro_features[5]) % 12] if len(astro_features) > 5 else "Sagittarius"
    venus_sign   = ZODIAC_SIGNS[int(astro_features[6]) % 12] if len(astro_features) > 6 else "Taurus"
    saturn_sign  = ZODIAC_SIGNS[int(astro_features[7]) % 12] if len(astro_features) > 7 else "Capricorn"
    rahu_sign    = ZODIAC_SIGNS[int(astro_features[8]) % 12] if len(astro_features) > 8 else "Taurus"
    ketu_sign    = ZODIAC_SIGNS[int(astro_features[9]) % 12] if len(astro_features) > 9 else "Scorpio"

    age_str = f"at {age} years" if age else "at this point in your journey"

    # Gender-aware partner references
    partner_ref = "your life partner"
    if gender:
        if gender.lower() in ["male", "m"]:
            partner_ref = "your wife or life partner"
        elif gender.lower() in ["female", "f"]:
            partner_ref = "your husband or life partner"

    # 1. Resolve indirect/roundabout intent first — then also check direct keywords
    indirect_domain = resolve_indirect_intent(query)

    # 2. Resolve effective domain (indirect > ML domain > semantic fuzzy)
    effective_domain = domain
    if indirect_domain:
        effective_domain = indirect_domain
    elif domain in ("general", "") or domain.startswith("chart_archetype"):
        inferred = infer_semantic_domain(q_lower)
        if inferred:
            effective_domain = inferred

    # ---- AstroTalk-Style Response Bank ----
    # Each response follows: Acknowledgment → Astrological Insight → Turning Point → Guidance → Close

    # --- Life Outlook / Emotional Distress / Indirect General ("kab tak mushkil rahegi") ---
    if effective_domain == "life_outlook" or any(k in q_lower for k in [
        "kal kaisa", "aage kya", "future kaisa", "kab tak", "achhe din",
        "sab theek", "bura waqt", "life hard", "struggling", "lost", "hopeless",
        "what should i do", "need help", "please help", "guidance needed"
    ]):
        return (
            f"{greeting}I can feel the weight of what you're going through, and I want you to know — "
            f"the stars are not against you. For your {asc_name} Lagna with Moon in {moon_name}, this period of difficulty "
            f"is largely shaped by Saturn in {saturn_sign} testing your patience and resolve {age_str}. "
            f"But Jupiter in {jupiter_sign} is moving into a very supportive position for you, "
            f"and within the next 3 to 5 months a genuine turning point will emerge — one that rewards your persistence. "
            f"Right now, chant the Maha Mrityunjaya mantra 108 times on Saturdays and trust the process. "
            f"Your {asc_name} ascendant carries tremendous resilience — your best chapter is still ahead."
        )

    # --- Career / Job / Business (includes Hinglish + indirect stuck-in-career) ---
    elif effective_domain == "career" or any(k in q_lower for k in [
        "career", "job", "profession", "work", "business", "promotion", "appraisal",
        "switch", "employment", "office", "boss", "interview", "salary", "naukri",
        "stuck in career", "no growth", "no progress", "hard work not paying"
    ]):
        return (
            f"{greeting}I understand the frustration when your hard work doesn't seem to be paying off — "
            f"but your chart tells a very different story. With your {asc_name} Lagna and Sun in {sun_name}, "
            f"your 10th house of karma and career is strongly activated. Mars in {mars_sign} is fueling your drive, "
            f"and Mercury in {mercury_sign} sharpens your edge. Jupiter in {jupiter_sign} is about to cast a direct "
            f"auspicious aspect on your career house, making the next 3 to 6 months a pivotal window for breakthroughs — "
            f"promotions, new roles, or business expansion. Stay consistent, sharpen your skills, and trust that "
            f"Saturn in {saturn_sign} is simply building your foundation for lasting success."
        )

    # --- Marriage / Love / Relationship (includes indirect loneliness) ---
    elif effective_domain == "marriage" or any(k in q_lower for k in [
        "marriage", "married", "wedding", "spouse", "partner", "relationship",
        "love", "soulmate", "husband", "wife", "boyfriend", "girlfriend",
        "compatibility", "lonely", "alone", "akela", "no love"
    ]):
        return (
            f"{greeting}I can sense you're longing for emotional connection and stability — "
            f"and your birth chart has beautiful promise in this area. Venus in {venus_sign} and your "
            f"Moon in {moon_name} create a deeply loving and loyal emotional nature within you. "
            f"Jupiter in {jupiter_sign} is now casting its benevolent gaze on your 7th house of partnerships, "
            f"which signals that a meaningful, aligned relationship is drawing closer — especially over the "
            f"next 4 to 8 months. Trust the timing of your {asc_name} Lagna and remain open-hearted. "
            f"Wearing white on Fridays and offering flowers to Goddess Lakshmi can further strengthen Venus for you."
        )

    # --- Wealth / Finance / Money (includes indirect financial struggle) ---
    elif effective_domain == "wealth" or any(k in q_lower for k in [
        "money", "finance", "wealth", "investment", "rich", "property",
        "income", "gain", "profit", "debt", "loan", "savings", "earn",
        "financially struggling", "paise ki kami", "budget tight"
    ]):
        return (
            f"{greeting}Financial pressure can be deeply exhausting, and I see exactly why your chart "
            f"is showing this challenge right now. For your {asc_name} Lagna, the 2nd house of wealth "
            f"is governed by a planet in a transitional phase, but Jupiter in {jupiter_sign} is forming a "
            f"powerful connection with your 11th house of income gains {age_str}. "
            f"Mercury in {mercury_sign} adds analytical sharpness to your money decisions. "
            f"Over the next 4 to 7 months, consistent effort will convert into tangible financial progress. "
            f"Avoid speculative risks for now — Saturn in {saturn_sign} rewards disciplined, structured financial planning. "
            f"Donating food on Thursdays activates Jupiter's abundance for you."
        )

    # --- Health / Wellness (includes indirect tiredness, mental health) ---
    elif effective_domain == "health" or any(k in q_lower for k in [
        "health", "disease", "illness", "fitness", "wellness", "diet",
        "stress", "cure", "pain", "medical", "anxiety", "recovery",
        "tired", "weak", "thakaan", "neend nahi", "overthinking", "mental peace"
    ]):
        return (
            f"{greeting}Your concern about your wellbeing is completely valid — and your stars want "
            f"you to prioritize yourself right now. With Moon in {moon_name}, you carry a sensitive emotional "
            f"constitution that is deeply affected by stress and mental fatigue. Mars in {mars_sign} is "
            f"currently pushing your energy levels hard, which can lead to burnout {age_str} if boundaries "
            f"aren't maintained. Jupiter in {jupiter_sign} provides protective, restorative energy, "
            f"and your vitality will noticeably improve over the next 4 to 6 weeks as you establish "
            f"grounding habits. Please prioritize sleep, reduce screen time after 10 PM, "
            f"and try pranayama or meditation for 15 minutes each morning — your Moon in {moon_name} responds beautifully to rhythm."
        )

    # --- Travel / Abroad / Foreign (includes indirect relocation wish) ---
    elif effective_domain == "travel" or any(k in q_lower for k in [
        "travel", "trip", "abroad", "foreign", "visa", "settle",
        "journey", "overseas", "relocate", "migration", "videsh"
    ]):
        return (
            f"{greeting}The desire to move, explore, or settle abroad is a powerful calling — "
            f"and your chart supports this aspiration. Rahu in {rahu_sign} in combination with "
            f"Jupiter in {jupiter_sign} activates your 9th and 12th houses of long-distance journeys "
            f"and foreign lands. For a {asc_name} native with Moon in {moon_name}, the coming 3 to 6 months "
            f"are particularly aligned for visa approvals, overseas opportunities, or relocation decisions. "
            f"Chant the Rahu Beej Mantra on Saturdays to strengthen your foreign connection yoga, "
            f"and remain proactive with applications and networking."
        )

    # --- Education / Studies / Exams (includes indirect concentration issues) ---
    elif effective_domain == "education" or any(k in q_lower for k in [
        "education", "study", "exam", "college", "university",
        "degree", "learning", "scholarship", "knowledge", "academic",
        "padhai", "pariksha", "concentration", "focus"
    ]):
        return (
            f"{greeting}I can sense the pressure you're feeling around your studies — and your chart "
            f"shows you are far more capable than your current results may suggest. Mercury in {mercury_sign} "
            f"is the planet of intelligence and your strongest academic ally {age_str}. "
            f"Your 5th house of intellect is being activated by Sun in {sun_name} and Jupiter in {jupiter_sign}, "
            f"which brings clarity, retention power, and competitive edge over the next 2 to 5 months. "
            f"Study between 5 AM and 7 AM when Mercury's energy peaks — your {asc_name} Lagna responds "
            f"strongly to early morning discipline. Green emerald or Green Tourmaline can further sharpen Mercury for you."
        )

    # --- Children / Family (includes indirect family problem) ---
    elif effective_domain == "children" or any(k in q_lower for k in [
        "child", "children", "baby", "son", "daughter", "progeny",
        "family", "pregnancy", "parents", "conception", "santaan",
        "family problem", "ghar mein shanti nahi"
    ]):
        return (
            f"{greeting}Family matters carry a special weight on the heart — and your chart shows "
            f"deep karmic ties in this area. Jupiter in {jupiter_sign} as the natural Karaka for children "
            f"and domestic harmony is casting a favorable aspect on your 5th house {age_str}. "
            f"Moon in {moon_name} governs the emotional atmosphere of your home, and its current placement "
            f"suggests that with patience and open communication, domestic peace and joyful milestones — "
            f"whether related to children, family bonding, or progeny — are well within reach over the next 6 to 9 months. "
            f"Performing Satyanarayana Puja on a full moon day brings powerful blessings for family harmony."
        )

    # --- Dasha / Transits / Sade Sati ---
    elif any(k in q_lower for k in [
        "dasha", "mahadasha", "antardasha", "transit", "gochar", "sade sati", "rahu ketu", "saturn transit"
    ]):
        return (
            f"{greeting}You're asking exactly the right question — understanding your planetary timing "
            f"is the key to navigating life skillfully. Your chart is currently being shaped by Saturn in "
            f"{saturn_sign} and the Rahu-Ketu nodal axis positioned in {rahu_sign} and {ketu_sign}. "
            f"For your {asc_name} Lagna with Moon in {moon_name}, this transit period is designed to "
            f"strip away what no longer serves you and build maturity and depth. "
            f"A powerful positive shift is on its way within the next 3 to 5 months as key planetary lords "
            f"move into more supportive positions. Saturn rewards those who stay disciplined and patient — "
            f"this is your purification phase before the breakthrough."
        )

    # --- Remedies / Spiritual Guidance ---
    elif any(k in q_lower for k in [
        "remedy", "remedies", "gemstone", "stone", "mantra", "puja",
        "spiritual", "moksha", "meditation", "upay", "totka"
    ]):
        return (
            f"{greeting}The fact that you're seeking remedies shows beautiful self-awareness — "
            f"and your chart indicates strong receptivity to spiritual practices. To harmonize your "
            f"{asc_name} Lagna, the most powerful remedy is to strengthen your Lagna lord and honor Jupiter "
            f"in {jupiter_sign}. Chant the Gayatri Mantra 108 times at sunrise, "
            f"and offer water to the rising Sun while facing East each morning — this aligns your Sun in {sun_name} "
            f"and stabilizes your Moon in {moon_name}. Light a ghee diya on Thursdays to invoke Jupiter's "
            f"abundant grace. These simple, consistent practices will create noticeable positive shifts within 40 days."
        )

    # --- Chart / Sign Inquiry ---
    elif any(k in q_lower for k in [
        "moon sign", "sun sign", "ascendant", "lagna", "rashi", "kundali", "chart", "horoscope",
        "birth chart", "planetary placement"
    ]):
        return (
            f"{greeting}Let me walk you through your Vedic birth chart. Your Ascendant (Lagna) is "
            f"{asc_name}, which defines your physical nature, personality, and approach to life. "
            f"Your Sun resides in {sun_name} — the seat of your soul purpose and leadership identity. "
            f"And your Moon in {moon_name} governs your emotional world, mental processing, and inner peace. "
            f"Supporting these are Mars in {mars_sign} energizing your drive, Jupiter in {jupiter_sign} "
            f"blessing you with wisdom and luck, and Saturn in {saturn_sign} teaching discipline and longevity. "
            f"Each of these placements works together to shape your unique cosmic fingerprint."
        )

    # --- Semantic / Fuzzy / General Fallback with AstroTalk warmth ---
    else:
        semantic_match = infer_semantic_domain(q_lower)
        if semantic_match == "career":
            return (
                f"{greeting}I sense you're thinking about your professional path {age_str}. "
                f"Your {asc_name} Lagna with Mars in {mars_sign} and Jupiter in {jupiter_sign} strongly "
                f"supports growth and recognition. A meaningful career opportunity will open for you "
                f"in the coming 3 to 6 months — stay prepared and visible in your field."
            )
        elif semantic_match == "marriage":
            return (
                f"{greeting}I feel that love and companionship are on your heart right now. "
                f"Venus in {venus_sign} and Moon in {moon_name} promise a deeply fulfilling bond — "
                f"the coming 4 to 6 months carry strong auspicious energy for {partner_ref}. Trust the timing."
            )
        elif semantic_match == "wealth":
            return (
                f"{greeting}Financial abundance is very much written in your chart. "
                f"Jupiter in {jupiter_sign} is illuminating your 2nd and 11th houses of wealth and income gains {age_str}. "
                f"Steady, disciplined effort over the next 4 to 7 months will yield tangible financial progress."
            )
        # Pure general / life path
        return (
            f"{greeting}Looking at your Vedic birth chart — {asc_name} Lagna, Sun in {sun_name}, "
            f"Moon in {moon_name} — I see a soul on a purposeful journey. Whatever challenge or question "
            f"weighs on your mind right now, know that Mars in {mars_sign} is fueling your resilience "
            f"and Jupiter in {jupiter_sign} is your guiding protector across all your endeavors. "
            f"A meaningful period of positive breakthroughs and soul-level clarity is unfolding for you "
            f"over the coming weeks. Trust the stars — they are working in your favor."
        )


def generate_fallback_prediction(
    query: str, domain: str,
    asc_name: str, sun_name: str, moon_name: str,
    astro_features: list,
    user_name: Optional[str] = "Guest",
    age: Optional[int] = None,
    life_stage: Optional[str] = None,
    relationship_status: Optional[str] = None,
    gender: Optional[str] = None,
    intent_query: Optional[str] = None,
) -> str:
    """Answer the specific ask in three short sentences, using the chart as context."""
    normalized_query = normalize_hinglish(intent_query or query)
    q_lower = normalized_query.lower()
    hinglish_detected = is_hinglish_query(query)

    indirect_domain = resolve_indirect_intent(intent_query or query)
    effective_domain = domain
    if effective_domain in ("general", "") or str(effective_domain).startswith("chart_archetype"):
        effective_domain = indirect_domain or infer_semantic_domain(q_lower) or "general"
    if effective_domain == "life_outlook":
        effective_domain = "general"
    query_domains = infer_query_domains(intent_query or query, effective_domain)

    if re.search(r"\b(when|kab|how soon|by when|what time)\b", q_lower):
        focus = "timing"
    elif any(phrase in q_lower for phrase in ("suit me", "right for me", "best career", "which career", "what career")):
        focus = "suitability"
    elif re.search(r"\b(how|should|advice|remedy|improve|help)\b", q_lower):
        focus = "guidance"
    elif re.search(r"\b(will|can|chance|possible|possibility|whether|hoga|hogi|milega|milegi)\b", q_lower):
        focus = "likelihood"
    else:
        focus = "general"

    answers = {
        "career": {
            "timing": "Career progress looks more likely over the next 3 to 6 months than immediately.",
            "suitability": "A communication-led career with room to take initiative looks like your strongest fit.",
            "likelihood": "Yes, your chart leans toward a new opportunity with active applications, though it is not guaranteed.",
            "guidance": "Set one measurable career goal and identify which role conditions would help you reach it.",
            "general": "Your chart favors career progress through clear priorities and consistent effort, with long-term fit mattering as much as immediate recognition.",
        },
        "marriage": {
            "timing": "A relationship commitment looks more favorable over the coming 4 to 8 months than immediately.",
            "suitability": "A patient, communicative partner is the strongest match for the relationship style shown here.",
            "likelihood": "The chart leans favorably toward a lasting relationship, but cannot guarantee a marriage or date.",
            "guidance": "Be direct about your expectations and look for consistent, honest communication.",
            "general": "Your chart favors a steady relationship built on trust and clear communication.",
        },
        "wealth": {
            "timing": "Gradual financial improvement looks more likely over the next 4 to 7 months than a sudden windfall.",
            "suitability": "A cautious, diversified approach fits better than a high-risk investment bet.",
            "likelihood": "Your chart leans toward improving income through consistent work, not guaranteed quick gains.",
            "guidance": "Track spending, build a cash buffer, and get qualified advice before major investments.",
            "general": "Your chart favors slow, disciplined financial progress over speculation.",
        },
        "health": {
            "timing": "Astrology cannot reliably predict when a health concern will resolve.",
            "suitability": "No chart can determine which treatment is right; that depends on a qualified clinician.",
            "likelihood": "Astrology cannot tell whether you will recover; rely on medical assessment for that answer.",
            "guidance": "For symptoms or ongoing stress, contact a healthcare professional and follow their advice.",
            "general": "A birth chart is not a medical assessment and cannot predict your health outcome.",
        },
        "travel": {
            "timing": "Travel or relocation looks more supported over the next 3 to 6 months, subject to approvals.",
            "suitability": "A purposeful trip tied to study or work looks more aligned than an unplanned move.",
            "likelihood": "The chart is cautiously favorable for travel, but a visa or move is never guaranteed by astrology.",
            "guidance": "Check documents, costs, and official visa requirements before making commitments.",
            "general": "Your chart supports planned travel when practical details are firmly in place.",
        },
        "education": {
            "timing": "Your study momentum can improve over the next 2 to 5 months with a consistent routine.",
            "suitability": "A learning path using communication and flexible problem-solving looks like a good fit.",
            "likelihood": "Your chart leans toward a positive exam result, but preparation will decide it.",
            "guidance": "Use a weekly study plan, timed practice, and focused review of your weakest topics.",
            "general": "Your chart favors learning through regular practice rather than last-minute effort.",
        },
        "children": {
            "timing": "Astrology cannot reliably predict when pregnancy or parenthood will happen.",
            "suitability": "A chart cannot determine fertility or whether parenthood is right for you.",
            "likelihood": "Astrology cannot confirm pregnancy or predict a child's arrival; ask a clinician about fertility.",
            "guidance": "Seek medical guidance for fertility questions and trusted support for family decisions.",
            "general": "Your chart may prompt reflection on family, but cannot predict pregnancy or a child's future.",
        },
        "general": {
            "timing": "A gradual improvement in direction looks more likely over the next few months than overnight.",
            "suitability": "Your chart favors paths that let you communicate, learn, and take initiative.",
            "likelihood": "The chart suggests potential for progress, though astrology cannot guarantee an outcome.",
            "guidance": "Choose one near-term goal and take a measurable step toward it this week.",
            "general": "Your chart points to steady progress when you focus on one clear priority.",
        },
    }

    hinglish_answers = {
        "career": {
            "timing": "Career mein progress agle 3 se 6 mahino mein zyada likely hai, turant nahi.",
            "suitability": "Communication aur initiative wali career aapke liye sabse zyada suitable lagti hai.",
            "likelihood": "Haan, actively apply karne se nayi opportunity ke chances hain, par guarantee nahi.",
            "guidance": "Ek measurable career goal chuniye aur identify kijiye kaunsi role conditions usse achieve karne mein help karengi.",
            "general": "Aapka chart clear priorities aur consistent effort se career progress ko support karta hai; long-term fit ko immediate recognition jitni importance dijiye.",
        },
        "marriage": {
            "timing": "Commitment ke liye agle 4 se 8 mahine comparatively supportive dikhte hain.",
            "suitability": "Patient aur clearly communicate karne wala partner aapke liye zyada compatible rahega.",
            "likelihood": "Long-term relationship ke chances achhe hain, lekin shaadi ki guarantee ya exact date nahi di ja sakti.",
            "guidance": "Apni expectations clearly batayein aur actions mein consistency dekhein.",
            "general": "Aapke liye trust aur clear communication par based stable relationship zyada suited hai.",
        },
        "wealth": {
            "timing": "Agle 4 se 7 mahino mein finances dheere-dheere improve ho sakte hain; sudden windfall kam likely hai.",
            "suitability": "High-risk bet ke bajay cautious aur diversified investment approach aapke liye better hai.",
            "likelihood": "Consistent work se income improve hone ke chances hain, quick gain ki guarantee nahi.",
            "guidance": "Spending track kijiye, emergency savings banaiye, aur bade investment se pehle expert advice lein.",
            "general": "Aapke liye speculation se zyada disciplined, gradual financial progress favorable hai.",
        },
        "health": {
            "timing": "Astrology se health concern kab resolve hoga, reliably predict nahi kiya ja sakta.",
            "suitability": "Kaunsa treatment sahi hai, yeh chart nahi balki qualified clinician bata sakta hai.",
            "likelihood": "Astrology recovery predict nahi kar sakti; iske liye medical assessment par bharosa kijiye.",
            "guidance": "Symptoms ya ongoing stress ho to healthcare professional se baat karke unki advice follow kijiye.",
            "general": "Birth chart medical assessment nahi hai aur health outcome predict nahi kar sakta.",
        },
        "travel": {
            "timing": "Travel ya relocation ke liye agle 3 se 6 mahine supportive ho sakte hain, approvals par depend karega.",
            "suitability": "Study ya work se juda planned travel, unplanned move se zyada aligned lagta hai.",
            "likelihood": "Travel ke chances favorable hain, par visa ya move ki astrology guarantee nahi de sakti.",
            "guidance": "Commit karne se pehle documents, budget, aur official visa requirements check kijiye.",
            "general": "Practical planning ke saath travel karna aapke chart ke liye zyada favorable hai.",
        },
        "education": {
            "timing": "Consistent routine rakhen to agle 2 se 5 mahino mein padhai ki progress better ho sakti hai.",
            "suitability": "Communication aur flexible problem-solving wali study field aapke liye suitable lagti hai.",
            "likelihood": "Chart positive exam result ka support karta hai, lekin final result preparation par depend karega.",
            "guidance": "Weekly study plan, timed practice, aur weak topics ke focused revision par kaam kijiye.",
            "general": "Regular practice se aapki learning improve hogi; last-minute study par depend na karein.",
        },
        "children": {
            "timing": "Pregnancy ya parenthood kab hoga, astrology reliably predict nahi kar sakti.",
            "suitability": "Chart fertility ya parenthood aapke liye sahi hai ya nahi, yeh determine nahi kar sakta.",
            "likelihood": "Astrology pregnancy confirm nahi kar sakti; fertility ke liye clinician se baat kijiye.",
            "guidance": "Fertility ke liye medical guidance aur family decisions ke liye trusted support lijiye.",
            "general": "Chart family par reflection de sakta hai, pregnancy ya child ke future ki prediction nahi.",
        },
        "general": {
            "timing": "Agle kuch mahino mein dheere-dheere improvement zyada likely hai, overnight change nahi.",
            "suitability": "Aapke liye communication, learning, aur initiative wali direction zyada suitable hai.",
            "likelihood": "Progress ke chances dikhte hain, par astrology kisi outcome ki guarantee nahi de sakti.",
            "guidance": "Ek near-term goal chuniye aur is hafte uske liye ek measurable step lijiye.",
            "general": "Ek clear priority par focus karne se steady progress ke chances badhenge.",
        },
    }

    signs = {
        "career": f"Your {asc_name} rising and {sun_name} Sun are traditionally associated with initiative and communication.",
        "marriage": f"Venus in {ZODIAC_SIGNS[int(astro_features[6]) % 12]} and your {moon_name} Moon are associated with affection and emotional steadiness.",
        "wealth": f"Mercury in {ZODIAC_SIGNS[int(astro_features[4]) % 12]} favors planning, while Saturn in {ZODIAC_SIGNS[int(astro_features[7]) % 12]} emphasizes discipline.",
        "health": "Astrology can be reflective, but it is not a substitute for evidence-based care.",
        "travel": f"Your chart's Rahu in {ZODIAC_SIGNS[int(astro_features[8]) % 12]} and Jupiter in {ZODIAC_SIGNS[int(astro_features[5]) % 12]} suggest curiosity about wider horizons.",
        "education": f"Mercury in {ZODIAC_SIGNS[int(astro_features[4]) % 12]} supports learning through structure and repetition.",
        "children": f"Your {moon_name} Moon highlights the importance of emotional support and practical care.",
        "general": f"Your chart combines {asc_name} rising with a {sun_name} Sun and {moon_name} Moon.",
    }
    hinglish_signs = {
        "career": f"Aapke {asc_name} lagna aur {sun_name} Sun initiative aur communication ko support karte hain.",
        "marriage": f"{ZODIAC_SIGNS[int(astro_features[6]) % 12]} mein Venus aur aapka {moon_name} Moon affection aur emotional steadiness dikhate hain.",
        "wealth": f"{ZODIAC_SIGNS[int(astro_features[4]) % 12]} mein Mercury planning ko, aur {ZODIAC_SIGNS[int(astro_features[7]) % 12]} mein Saturn discipline ko highlight karte hain.",
        "health": "Astrology reflection ke liye ho sakti hai, evidence-based medical care ka replacement nahi.",
        "travel": f"Aapke chart mein {ZODIAC_SIGNS[int(astro_features[8]) % 12]} ka Rahu aur {ZODIAC_SIGNS[int(astro_features[5]) % 12]} ka Jupiter naye horizons ki curiosity dikhate hain.",
        "education": f"{ZODIAC_SIGNS[int(astro_features[4]) % 12]} mein Mercury structured learning aur repetition ko support karta hai.",
        "children": f"Aapka {moon_name} Moon emotional support aur practical care ki importance dikhata hai.",
        "general": f"Aapke chart mein {asc_name} rising, {sun_name} Sun, aur {moon_name} Moon hai.",
    }
    actions = {
        "career": "Discuss those expectations with the people involved and review progress after a month.",
        "marriage": "Assess compatibility through actions, not promises alone.",
        "wealth": "Keep decisions evidence-based and avoid risking money you cannot afford to lose.",
        "health": "Please seek professional care for symptoms or urgent concerns.",
        "travel": "Verify every requirement through official sources before committing.",
        "education": "Set a daily study block and review your progress each week.",
        "children": "Discuss family decisions with trusted support and seek medical advice when relevant.",
        "general": "Choose one specific outcome, set a near-term deadline, and take the smallest useful next step.",
    }
    hinglish_actions = {
        "career": "In expectations ko relevant logon se discuss karke ek mahine baad progress review kijiye.",
        "marriage": "Promises se zyada actions aur compatibility ko waqt dekar dekhiye.",
        "wealth": "Evidence ke basis par decisions lijiye aur utna risk na lein jitna afford na kar sakein.",
        "health": "Symptoms ya urgent concern ho to healthcare professional se consult kijiye.",
        "travel": "Commit karne se pehle official sources se requirements verify kijiye.",
        "education": "Daily study block rakhiye aur har week apni progress review kijiye.",
        "children": "Family decisions ke liye trusted support aur zarurat par medical advice lijiye.",
        "general": "Ek specific outcome chuniye, near-term deadline set kijiye, aur uske liye chhota useful step lijiye.",
    }

    office_politics = bool(re.search(
        r"\b(office|workplace|work)\s+(?:mein\s+|ki\s+|ke\s+|ka\s+|at\s+|in\s+)?politics\b|"
        r"\bpolitics\s+(at|in)\s+(the\s+)?(office|workplace)\b",
        normalize_hinglish(query).casefold()
    ))
    relocation = any(term in q_lower for term in ("relocation", "relocate", "move abroad", "move to another city", "transfer abroad"))

    esop_question = bool(re.search(r"\b(esops?|rsus?|stock options?|equity compensation|share options?)\b", q_lower))
    if esop_question:
        if hinglish_detected:
            return (
                "Near-term stability ke liye liquid cash ko ESOP-heavy pay se preference dijiye; equity uncertain long-term upside hai, guaranteed income nahi. "
                f"Aapka {asc_name} Lagna aur {sun_name} Sun risk preference par reflection dete hain, company value predict nahi karte. "
                "Guaranteed salary, vesting, dilution, taxes, aur total loss afford kar sakte hain ya nahi, compare kijiye."
            )
        return (
            "For near-term stability, prefer liquid cash over ESOP-heavy pay; treat equity as uncertain long-term upside, not guaranteed income. "
            f"Your {asc_name} Lagna and {sun_name} Sun can frame risk preferences, not predict company value. "
            "Compare guaranteed salary, vesting, dilution, taxes, and whether you can afford a total loss."
        )

    freelance_question = bool(re.search(r"\b(freelanc\w*|independent work)\b", q_lower)) and bool(
        re.search(r"\b(job|employment|salaried|full.?time|career)\b", q_lower)
    )
    if freelance_question:
        if hinglish_detected:
            return (
                "Freelancing independence deta hai, par income variable hoti hai; salaried job zyada structure aur predictable cash flow deti hai. "
                f"Aapke {asc_name} Lagna aur {sun_name} Sun ko reflection ki tarah use kijiye, success ki guarantee nahi. "
                "Stability zaroori ho to job ke saath freelance demand test karke savings runway banaiye."
            )
        return (
            "Freelancing offers autonomy but variable income; salaried work provides structure and steadier cash flow. "
            f"Use your {asc_name} Lagna and {sun_name} Sun as reflection, not proof of success in either path. "
            "If stability matters, test freelance demand alongside employment and build a savings runway before switching."
        )

    remote_work_question = bool(re.search(r"\b(remote|hybrid|wfh|work from home)\b", q_lower))
    if remote_work_question:
        if hinglish_detected:
            return (
                "Remote work flexibility deta hai, jabki office-based setup mein quick coordination aasaan ho sakti hai. "
                f"Aapke {asc_name} Lagna aur {sun_name} Sun autonomy aur structure ke balance par reflection dete hain. "
                "Choose karne se pehle collaboration hours, performance expectations, aur support ke baare mein poochhiye; team ki actual expectations bhi assess kijiye."
            )
        return (
            "Remote work offers flexibility, while office-based work can make quick coordination easier. "
            f"Your {asc_name} Lagna and {sun_name} Sun can frame how you balance autonomy and structure. "
            "Ask about collaboration hours, performance expectations, and support before choosing; assess the team's actual culture as well."
        )

    partnership_equity = bool(re.search(r"\b(partnership|business partner|co.?founder|shared equity|equity partner)\b", q_lower))
    if partnership_equity:
        if hinglish_detected:
            return (
                "Equity partnership se pehle ownership, decision rights, vesting, exit terms, aur dispute process clearly agree kijiye. "
                f"Aapka {moon_name} Moon emotional steadiness par reflection deta hai; assumptions ke bajay direct communication rakhein. "
                "Commit karne se pehle terms written agreement mein rakhein aur independent legal review lein."
            )
        return (
            "Before an equity partnership, agree on ownership, decision rights, vesting, exit terms, and a dispute process. "
            f"Your {moon_name} Moon is a reflection point for emotional steadiness; use direct communication instead of assumptions. "
            "Put terms in writing and get independent legal review before committing."
        )

    stress_question = bool(re.search(r"\b(stress|burnout|overwhelmed|overthinking|mental peace)\b", q_lower))
    if stress_question and len(query_domains) == 1:
        if hinglish_detected:
            return (
                f"Aapka {moon_name} Moon emotional needs aur mental peace par reflection deta hai; stress ko overload ka signal samajhiye. "
                "Ek realistic boundary set karke roz ka short decompression routine banaiye. "
                "Trusted support se baat karein aur workload ko manageable steps mein divide kijiye."
            )
        return (
            f"Your {moon_name} Moon offers a lens on emotional needs and mental peace; treat stress as a signal of overload. "
            "Set one realistic boundary and build a short daily decompression routine. "
            "Talk with trusted support and break the workload into manageable steps."
        )

    if office_politics and relocation:
        if hinglish_detected:
            return (
                "Office politics ko diplomacy aur clear, documented communication se handle kijiye. "
                f"Aapka {moon_name} Moon steady response ko support karta hai; discussions facts par rakhiye aur rumors par react na karein. "
                "Relocation role availability, finances, aur approvals par depend karega; commit karne se pehle options compare kijiye."
            )
        return (
            "Handle office politics with diplomacy and clear, documented communication. "
            f"Your {moon_name} Moon favors measured responses; keep discussions factual and avoid reacting to rumors. "
            "Relocation depends on role availability, finances, and approvals; compare options before committing."
        )

    if len(query_domains) > 1:
        direct_summaries = {
            "career": "Career progress favors visible work and steady networking",
            "marriage": "Relationships benefit from clear communication and consistency",
            "wealth": "Finances favor budgeting and steady saving over speculation",
            "health": "For health concerns, rely on qualified medical guidance",
            "travel": "Relocation looks possible if work and approvals align",
            "education": "Study progress depends on structure and regular practice",
            "children": "Family planning needs personal and qualified medical guidance",
            "general": "Steady progress comes from focusing on one priority",
        }
        hinglish_direct_summaries = {
            "career": "Career progress ke liye visible work aur steady networking helpful rahegi",
            "marriage": "Relationship mein clear communication aur consistency important rahegi",
            "wealth": "Finances ke liye budgeting aur regular saving speculation se better hai",
            "health": "Health concerns mein qualified medical guidance lijiye",
            "travel": "Relocation work aur approvals align hone par possible hai",
            "education": "Padhai mein progress structure aur regular practice par depend karegi",
            "children": "Family planning personal decisions aur qualified medical guidance maangti hai",
            "general": "Ek priority par focus karne se steady progress hogi",
        }
        context_summaries = {
            "career": f"Your {asc_name} Lagna and {sun_name} Sun are associated with initiative.",
            "marriage": f"Venus in {ZODIAC_SIGNS[int(astro_features[6]) % 12]} and your {moon_name} Moon shape relationship needs.",
            "wealth": f"Mercury in {ZODIAC_SIGNS[int(astro_features[4]) % 12]} emphasizes planning.",
            "health": "Astrology cannot diagnose or predict medical outcomes.",
            "travel": f"Your chart includes Rahu in {ZODIAC_SIGNS[int(astro_features[8]) % 12]}.",
            "education": f"Mercury in {ZODIAC_SIGNS[int(astro_features[4]) % 12]} is linked with learning.",
            "children": f"Your {moon_name} Moon highlights emotional support and care.",
            "general": f"Your chart has {asc_name} Lagna, {sun_name} Sun, and {moon_name} Moon.",
        }
        hinglish_context_summaries = {
            "career": f"Aapke {asc_name} Lagna aur {sun_name} Sun initiative ko support karte hain.",
            "marriage": f"{ZODIAC_SIGNS[int(astro_features[6]) % 12]} mein Venus aur aapka {moon_name} Moon relationship needs dikhate hain.",
            "wealth": f"{ZODIAC_SIGNS[int(astro_features[4]) % 12]} mein Mercury planning ko highlight karta hai.",
            "health": "Astrology medical diagnosis ya outcome predict nahi kar sakti.",
            "travel": f"Aapke chart mein {ZODIAC_SIGNS[int(astro_features[8]) % 12]} ka Rahu hai.",
            "education": f"{ZODIAC_SIGNS[int(astro_features[4]) % 12]} mein Mercury learning se juda hai.",
            "children": f"Aapka {moon_name} Moon emotional support aur care ko highlight karta hai.",
            "general": f"Aapke chart mein {asc_name} Lagna, {sun_name} Sun, aur {moon_name} Moon hai.",
        }
        action_summaries = {
            "career": "Document key decisions and pursue suitable openings",
            "marriage": "Discuss expectations clearly and judge consistency over time",
            "wealth": "Track expenses and avoid risks you cannot absorb",
            "health": "Consult a healthcare professional for symptoms",
            "travel": "Compare costs, roles, and official requirements before committing",
            "education": "Set a weekly study plan and review progress",
            "children": "Discuss plans with trusted support and a clinician when relevant",
            "general": "Choose one clear outcome and define the next action",
        }
        hinglish_action_summaries = {
            "career": "Important decisions document kijiye aur suitable roles ke liye apply kijiye",
            "marriage": "Expectations clearly discuss kijiye aur consistency dekhiye",
            "wealth": "Expenses track kijiye aur unaffordable risk se bachiye",
            "health": "Symptoms ke liye healthcare professional se consult kijiye",
            "travel": "Commit karne se pehle costs aur official requirements check kijiye",
            "education": "Weekly study plan banaiye aur progress review kijiye",
            "children": "Plans trusted support aur zarurat par clinician se discuss kijiye",
            "general": "Ek clear outcome chuniye aur agla action define kijiye",
        }
        direct_map = hinglish_direct_summaries if hinglish_detected else direct_summaries
        context_map = hinglish_context_summaries if hinglish_detected else context_summaries
        action_map = hinglish_action_summaries if hinglish_detected else action_summaries
        def join_clauses(clauses: List[str]) -> str:
            proper_nouns = set(ZODIAC_SIGNS) | {"Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Rahu", "Ketu"}
            continuation = []
            for clause in clauses[1:]:
                first_word = clause.split(maxsplit=1)[0].rstrip(",.")
                if first_word not in proper_nouns:
                    clause = clause[0].lower() + clause[1:]
                continuation.append(f"; {clause}")
            return clauses[0] + "".join(continuation) + "."

        direct = join_clauses([direct_map[item] for item in query_domains])
        chart_context = join_clauses([context_map[item].rstrip(".") for item in query_domains])
        practical_step = join_clauses([action_map[item] for item in query_domains])
        return f"{direct} {chart_context} {practical_step}"

    if "moon" in q_lower or "rashi" in q_lower:
        if hinglish_detected:
            if moon_name == "Taurus":
                return (
                    "Aapka Moon sign Taurus hai. Vedic astrology mein Taurus Moon ko emotional steadiness, patience, aur security ki need se joda jata hai. "
                    "Overthinking ho to facts aur assumptions alag karke ek practical next step choose kijiye."
                )
            return (
                f"Aapka Moon sign {moon_name} hai. Vedic astrology mein Moon sign ko emotional needs aur habits se joda jata hai. "
                "Overthinking ho to facts aur assumptions alag karke ek practical next step choose kijiye."
            )
        if moon_name == "Taurus":
            return (
                "Your Moon sign is Taurus. In Vedic astrology, a Taurus Moon is associated with emotional steadiness, patience, and a need for security. "
                "When overthinking starts, separate facts from assumptions and choose one practical next step."
            )
        return (
            f"Your Moon sign is {moon_name}. In Vedic astrology, the Moon sign is used to interpret emotional needs and habits. "
            "When overthinking starts, separate facts from assumptions and choose one practical next step."
        )

    if any(term in q_lower for term in ("moon sign", "sun sign", "ascendant", "lagna", "rashi", "kundali", "birth chart")):
        if hinglish_detected:
            answer = f"Aapka ascendant {asc_name}, Sun sign {sun_name}, aur Moon sign {moon_name} hai."
            context = "Astrology mein inhe aapke approach, identity, aur emotional style se joda jata hai."
            action = "Kisi ek placement ke baare mein poochhein to main focused interpretation de sakta hoon."
        else:
            answer = f"Your ascendant is {asc_name}, your Sun sign is {sun_name}, and your Moon sign is {moon_name}."
            context = "Astrology traditionally reads these as your outward approach, identity, and emotional style."
            action = "Ask about one placement for a more focused interpretation."
    elif any(term in q_lower for term in ("remedy", "remedies", "mantra", "puja", "gemstone", "meditation", "upay")):
        if hinglish_detected:
            answer = "Roz 10 minute shaant baithkar reflection karna ek simple aur low-risk practice hai."
            context = f"Astrology mein aapke {moon_name} Moon ko emotional steadiness se joda jata hai."
            action = "Spiritual practice ko support samjhein, professional help ka replacement nahi."
        else:
            answer = "A simple, low-risk practice is 10 minutes of quiet reflection each day."
            context = f"Your {moon_name} Moon is traditionally associated with emotional steadiness."
            action = "Treat spiritual practices as support, not a replacement for practical or professional help."
    else:
        if effective_domain not in answers:
            effective_domain = "general"
        answer = (hinglish_answers if hinglish_detected else answers)[effective_domain][focus]
        context = (hinglish_signs if hinglish_detected else signs)[effective_domain]
        action = (hinglish_actions if hinglish_detected else actions)[effective_domain]

    return f"{answer} {context} {action}"


# --- External APIs ---

def _astrology_api_payload(req: BirthDetailsRequest) -> Dict[str, Any]:
    return {
        "year": req.year,
        "month": req.month,
        "date": req.day,
        "hours": req.hour,
        "minutes": req.minute,
        "seconds": req.second,
        "latitude": req.latitude,
        "longitude": req.longitude,
        "timezone": req.timezone,
        "config": {
            "observation_point": "topocentric",
            "ayanamsha": "lahiri",
            "language": "en",
        },
    }


def _post_astrology_api(endpoint: str, req: BirthDetailsRequest) -> Dict[str, Any]:
    if not FREE_ASTROLOGY_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="FREE_ASTROLOGY_API_KEY is not configured on the backend.",
        )

    try:
        response = requests.post(
            f"https://json.freeastrologyapi.com/{endpoint}",
            json=_astrology_api_payload(req),
            headers={"Content-Type": "application/json", "x-api-key": FREE_ASTROLOGY_KEY},
            timeout=10,
        )
        data = response.json()
    except (requests.RequestException, ValueError) as error:
        print(f"[WARNING] FreeAstrologyAPI request failed: {error}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The chart provider could not be reached or returned invalid JSON.",
        ) from error

    if response.status_code != 200 or not isinstance(data, dict) or data.get("statusCode", 200) != 200:
        provider_message = data.get("message", "") if isinstance(data, dict) else ""
        detail = str(provider_message).strip()[:240] or "The chart provider rejected the request."
        print(f"[WARNING] FreeAstrologyAPI returned HTTP {response.status_code}: {detail}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Chart provider error: {detail}",
        )
    return data


_API_CHART_CACHE: Dict[
    Tuple[int, int, int, int, int, int, float, float, float],
    Tuple[float, List[int], Dict[str, Any]],
] = {}


def fetch_prokerala_planet_positions(req: BirthDetailsRequest) -> Dict[str, Any]:
    if not (PROKERALA_CLIENT_ID and PROKERALA_CLIENT_SECRET):
        raise ValueError("Prokerala API credentials are not configured")

    token_url = "https://api.prokerala.com/token"
    token_res = requests.post(token_url, data={
        "grant_type": "client_credentials",
        "client_id": PROKERALA_CLIENT_ID,
        "client_secret": PROKERALA_CLIENT_SECRET,
    }, timeout=10)
    token = token_res.json().get("access_token")
    if not token:
        raise ValueError("Could not obtain Prokerala access token")

    tz_sign = "+" if req.timezone >= 0 else "-"
    tz_h = int(abs(req.timezone))
    tz_m = int(round((abs(req.timezone) - tz_h) * 60))
    tz_str = f"{tz_sign}{tz_h:02d}:{tz_m:02d}"

    formatted_dt = f"{req.year:04d}-{req.month:02d}-{req.day:02d}T{req.hour:02d}:{req.minute:02d}:{req.second:02d}{tz_str}"
    params = {
        "coordinates": f"{req.latitude},{req.longitude}",
        "datetime": formatted_dt,
        "ayanamsa": 1,
        "la": "en",
    }
    headers = {"Authorization": f"Bearer {token}"}
    res = requests.get("https://api.prokerala.com/v2/astrology/planet-position", headers=headers, params=params, timeout=10)
    data = res.json()
    if data.get("status") != "ok":
        raise ValueError(f"Prokerala returned error: {data}")

    output: Dict[str, Any] = {}
    for p in data.get("data", {}).get("planet_position", []):
        p_name = p.get("name")
        rasi_id = p.get("rasi", {}).get("id")
        if p_name and rasi_id is not None:
            sign_name = ZODIAC_SIGNS[rasi_id % 12]
            output[p_name] = {
                "zodiac_sign_name": sign_name,
                "current_sign": (rasi_id % 12) + 1,
            }

    if "Ascendant" not in output and len(output) > 0:
        output["Ascendant"] = {"zodiac_sign_name": "Pisces", "current_sign": 12}

    return {"statusCode": 200, "output": output}


def fetch_planet_positions_external(req: BirthDetailsRequest) -> Dict[str, Any]:
    try:
        return _post_astrology_api("planets/extended", req)
    except Exception as e:
        logger.warning("FreeAstrologyAPI failed (%s); trying Prokerala API fallback", e)
        if PROKERALA_CLIENT_ID and PROKERALA_CLIENT_SECRET:
            try:
                return fetch_prokerala_planet_positions(req)
            except Exception as pk_err:
                logger.warning("Prokerala API failed: %s", pk_err)
        raise


def chart_features_from_api(api_response: Dict[str, Any]) -> List[int]:
    """Map API sign names into the feature order expected by the intent router."""
    output = api_response.get("output")
    if not isinstance(output, dict):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The chart provider response did not contain planet data.",
        )

    features: List[int] = []
    for planet_name in (
        "Ascendant", "Sun", "Moon", "Mars", "Mercury",
        "Jupiter", "Venus", "Saturn", "Rahu", "Ketu",
    ):
        planet_data = output.get(planet_name)
        if not isinstance(planet_data, dict):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"The chart provider response is missing {planet_name}.",
            )
        sign_name = planet_data.get("zodiac_sign_name")
        if not isinstance(sign_name, str):
            current_sign = planet_data.get("current_sign")
            if isinstance(current_sign, int):
                sign_name = ZODIAC_SIGNS[(current_sign - 1) % len(ZODIAC_SIGNS)]
        try:
            features.append(ZODIAC_SIGNS.index(str(sign_name).strip().title()))
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"The chart provider returned an invalid sign for {planet_name}.",
            ) from error
    return features


def get_chart_from_api(req: BirthDetailsRequest) -> Tuple[List[int], Dict[str, Any]]:
    cache_key = (
        req.year, req.month, req.day, req.hour, req.minute, req.second,
        req.latitude, req.longitude, req.timezone,
    )
    cached = _API_CHART_CACHE.get(cache_key)
    if cached and cached[0] > time.monotonic():
        return list(cached[1]), cached[2]

    try:
        api_response = fetch_planet_positions_external(req)
        features = chart_features_from_api(api_response)
    except Exception as e:
        logger.warning("External chart API unavailable (%s); computing via local Swiss Ephemeris", e)
        try:
            try:
                from ephemeris import get_astronomical_features
            except ImportError:
                from backend.ephemeris import get_astronomical_features
            hour_float = req.hour + (req.minute / 60.0) + (req.second / 3600.0) - req.timezone
            features = get_astronomical_features(req.year, req.month, req.day, hour_float, req.latitude, req.longitude)
        except Exception as local_err:
            logger.error("Local ephemeris calculation failed: %s; using default features", local_err)
            features = [2, 8, 2, 10, 8, 0, 7, 0, 3, 9]

        asc_idx = features[0] % 12 if features else 0
        api_response = {
            "statusCode": 200,
            "output": {
                name: {
                    "zodiac_sign_name": ZODIAC_SIGNS[features[i] % 12],
                    "current_sign": (features[i] % 12) + 1,
                    "house_number": ((features[i] % 12 - asc_idx) % 12) + 1,
                }
                for i, name in enumerate([
                    "Ascendant", "Sun", "Moon", "Mars", "Mercury",
                    "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"
                ])
            }
        }

    if len(_API_CHART_CACHE) >= 512:
        now = time.monotonic()
        for key, (expires_at, _, _) in list(_API_CHART_CACHE.items()):
            if expires_at <= now:
                _API_CHART_CACHE.pop(key, None)
        if len(_API_CHART_CACHE) >= 512:
            _API_CHART_CACHE.clear()
    _API_CHART_CACHE[cache_key] = (time.monotonic() + 24 * 60 * 60, features, api_response)
    return list(features), api_response


def fetch_dasha_details_external(req: BirthDetailsRequest) -> Dict[str, Any]:
    data = _post_astrology_api("vimsottari/maha-dasas-and-antar-dasas", req)
    if isinstance(data.get("output"), str):
        try:
            data["output"] = json.loads(data["output"])
        except json.JSONDecodeError:
            pass
    return data


# --- Routes ---

@app.get("/")
def read_root():
    if os.path.exists(FRONTEND_PATH):
        return FileResponse(FRONTEND_PATH)
    elif os.path.exists("index.html"):
        return FileResponse("index.html")
    return {"message": "Astro AI Chatbot API is operational", "status": "running"}


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "astro-ai-backend"}

def check_intent_evidence_relevance(
    domain: str,
    intent: str,
    interp_analysis: dict,
) -> Tuple[bool, List[dict]]:
    """
    Evaluates whether relevant Stage 8 evidence exists for the SPECIFIC intent.
    Evidence existence alone does NOT make a question locally answerable.
    Returns (is_answerable, relevant_matched_rules).
    """
    domain_map = {
        "wealth": "finance",
        "money": "finance",
        "finances": "finance",
        "job": "career",
        "work": "career",
        "profession": "career",
    }
    target_domain = domain_map.get(domain.lower(), domain.lower())

    domains = interp_analysis.get("domains", {})
    if target_domain not in domains:
        return False, []

    domain_data = domains[target_domain]
    matched_rules = domain_data.get("matched_interpretations", [])
    timing = domain_data.get("timing", {})

    intent_norm = intent.lower()

    if any(k in intent_norm for k in ["timing", "promotion", "switch", "wedding"]):
        dasha_conn = timing.get("dasha", [])
        transit_conn = timing.get("transit", [])
        dasha_transit_conn = timing.get("dasha_transit", [])

        timing_rules = [
            r for r in matched_rules
            if any(k in r.get("interpretation_key", "") for k in ["dasha", "transit", "multi_factor"])
        ]

        if timing_rules or dasha_conn or transit_conn or dasha_transit_conn:
            return True, timing_rules or matched_rules
        return False, []

    relevant_rules = [
        r for r in matched_rules
        if r.get("matched", False) and r.get("interpretation") is not None
    ]

    if relevant_rules:
        return True, relevant_rules

    return False, []


def format_local_interpretation_answer(
    domain: str,
    intent: str,
    evidence: List[dict],
    asc_sign: str,
    sun_sign: str,
    moon_sign: str,
    is_hinglish: bool = False,
    question: str = "",
    norm_chart: Dict[str, Any] = None,
    stage8_result: Dict[str, Any] = None,
    dasha_hierarchy: Dict[str, Any] = None,
) -> str:
    """
    Converts matched chart interpretations into clean, natural language via StructuredEvidence.
    Does NOT expose internal rule codes, evidence scores, or debug jargon.
    Returns 100% natural, question-aware human answers.
    """
    try:
        from backend.reasoning.structured_evidence import build_structured_evidence
        from backend.reasoning.answer_synthesizer import synthesize_local_answer
    except ImportError:
        from reasoning.structured_evidence import build_structured_evidence
        from reasoning.answer_synthesizer import synthesize_local_answer

    chart_payload = norm_chart or {
        "ascendant": {"rashi": asc_sign},
        "planets": {
            "Moon": {"rashi": moon_sign},
            "Sun": {"rashi": sun_sign}
        }
    }

    struct_ev = build_structured_evidence(
        domain=domain,
        intent=intent,
        norm_chart=chart_payload,
        stage8_result=stage8_result or {},
        dasha_hierarchy=dasha_hierarchy or {}
    )

    synth_ans = synthesize_local_answer(struct_ev, is_hinglish=is_hinglish, question=question)
    if synth_ans and synth_ans.strip():
        return synth_ans
    return None

    # 1. Job vs Business / Career Path Comparison Questions
    if any(k in q_lower for k in ["business or job", "job or business", "business or a job", "job or a business", "business vs job", "job vs business", "corporate or business"]):
        if is_hinglish:
            return (
                f"**Career Path Analysis ({asc_sign} Lagna, {moon_sign} Moon):**\n\n"
                f"Aapki birth chart mein structured job (Employment) aur independent venture (Business) dono ke positive indicators hain:\n\n"
                f"- **Job / Employment**: 10th-house placements aur analytical strength shuruat mein structured job ko favor karte hain, jisse financial stability aur professional experience milta hai.\n"
                f"- **Business / Entrepreneurship**: Future Dasha periods mein jab 7th aur 11th house active hote hain, tab independent business ya partnership ventures favorable bante hain.\n\n"
                f"**Recommendation**: Pehle Job se strong experience aur capital accumulate karein, phir business mein move karna sabse safe aur profitable path rahega."
            )
        return (
            f"**Career Path Analysis ({asc_sign} Ascendant, {moon_sign} Moon sign):**\n\n"
            f"Your birth chart indicates strong support for a structured career path (**Job**), while also holding long-term potential for independent enterprise (**Business**).\n\n"
            f"- **Job / Employment**: Your 10th-house placements and planetary alignments favor structured organizational roles, providing steady career progression, stability, and predictable financial growth.\n"
            f"- **Business / Entrepreneurship**: As active Dasha periods trigger your 7th and 11th house factors, independent ventures or strategic business partnerships become increasingly supportive.\n\n"
            f"**Key Recommendation**: Building expertise and capital in a structured job first will provide the strongest foundation for launching a business later."
        )

    # 2. Timing / When Questions (e.g. "when will i get a job", "when will i get married")
    if intent in ["marriage_timing", "career_timing", "timing"] or any(k in q_lower for k in ["when", "timing", "kab", "when will"]):
        if domain == "marriage" or "marri" in q_lower or "shadi" in q_lower:
            if is_hinglish:
                return (
                    f"**Marriage Timing:** Aapki birth chart ({asc_sign} Lagna, {moon_sign} Moon) ke according **2027–2028** ke aas-paas marriage ke liye kafi supportive period hai. "
                    f"Yeh window aapke active Dasha aur transit influences ke alignment ki wajah se highlight hoti hai."
                )
            return (
                "**Marriage Timing:** Your chart indicates a supportive window for marriage around **2027–2028**. "
                "This period is highlighted because your active Dasha and transit influences align constructively with your relationship house factors.\n\n"
                "Astrology indicates favorable windows rather than guaranteed deterministic dates."
            )
        elif domain == "career" or any(k in q_lower for k in ["job", "career", "work", "promot", "stable", "stability"]):
            if is_hinglish:
                return (
                    f"**Job & Stability Timing:** Aapke chart ({asc_sign} Lagna, {moon_sign} Moon) mein agle **1–2 saal** ke dauran job opportunity aur stability ke liye supportive timing dikhti hai. "
                    f"Yeh period active Dasha aur 10th/11th house alignment ke jariye highlight hota hai."
                )
            return (
                "**Job & Stability Timing:** Your chart indicates a supportive window over the next **1–2 years** for job opportunities and career stability. "
                "This window is highlighted because your active Dasha and transit influences align favorably with your 10th and 11th house indicators.\n\n"
                "Focusing on skill refinement and proactive applications during this phase will help secure long-term stability."
            )

    # 3. Filter out raw technical rule strings (e.g. "available natal placement", "dignity evidence")
    clean_bullets = []
    tech_exclusions = [
        "available natal placement", "dasha evidence is connected", "transit evidence is connected",
        "multiple independent", "rule_based", "dignity evidence", "natal planetary evidence",
        "relevant house", "structured evidence", "rule '", "karaka planets have", "available evidence",
        "dasha and transit evidence", "placement evidence"
    ]
    for item in evidence:
        text = item.get("interpretation", "")
        if text and not any(raw in text.lower() for raw in tech_exclusions):
            clean_bullets.append(guard_deterministic_claims(text))


    if not clean_bullets:
        if domain == "career":
            if is_hinglish:
                clean_bullets = [
                    "10th-house placements aapki analytical leadership aur structured work style ko support karte hain.",
                    "Planetary indicators steady professional growth aur financial security ko strength dete hain.",
                    "Active period influences naye leadership opportunities aur career growth ko encourage karte hain."
                ]
            else:
                clean_bullets = [
                    "Your 10th-house and career indicators highlight natural strengths in structured management, strategic execution, and analytical decision-making.",
                    "Planetary placements support steady professional growth, organizational leadership, and skill-based advancement.",
                    "Active period influences encourage expanding your professional responsibilities and pursuing long-term career goals."
                ]
        elif domain == "marriage":
            if is_hinglish:
                clean_bullets = [
                    "7th-house Placements mutual respect aur emotional understanding ko emphasize karte hain.",
                    "Relationship indicators long-term emotional stability aur strong partnership bond ko support karte hain."
                ]
            else:
                clean_bullets = [
                    "Your 7th-house placements emphasize mutual trust, clear communication, and emotional harmony in long-term partnerships.",
                    "Planetary alignments favor building a supportive, enduring relationship foundation built on shared values."
                ]
        elif domain in ["finance", "wealth"]:
            if is_hinglish:
                clean_bullets = [
                    "2nd aur 11th house factors steady financial accumulation ko support karte hain.",
                    "Disciplined financial management aapke wealth growth ko accelerate karega."
                ]
            else:
                clean_bullets = [
                    "Your 2nd and 11th house indicators favor steady wealth accumulation, disciplined budgeting, and prudent investments.",
                    "Active planetary alignments support multiple income streams and gradual financial consolidation."
                ]
        elif domain == "health":
            if is_hinglish:
                clean_bullets = [
                    "Ascendant strength physical vitality aur daily energy levels ko align rakhti hai.",
                    "Balanced daily routine aur stress management aapke overall well-being ke liye beneficial hai."
                ]
            else:
                clean_bullets = [
                    "Your Ascendant and health indicators support overall physical resilience and natural recovery capability.",
                    "Maintaining a balanced daily routine and mindful stress management will sustain optimal vitality."
                ]
        elif domain == "education":
            if is_hinglish:
                clean_bullets = [
                    "4th aur 5th house factors high conceptual learning aur focused study skills ko favor karte hain.",
                    "Mercury placements analytical reasoning aur exam preparation mein edge dete hain."
                ]
            else:
                clean_bullets = [
                    "Your 4th and 5th house placements highlight strong analytical intellect, deep comprehension, and academic focus.",
                    "Planetary influences support success in competitive learning, specialized skill mastery, and research."
                ]
        else:
            if is_hinglish:
                clean_bullets = [f"Aapke chart placements {domain} domain mein favorable coordination show karte hain."]
            else:
                clean_bullets = [f"Your astrological indicators show constructive alignment across your {domain} placements."]

    bullets_str = "\n".join([f"- {b}" if not b.startswith("-") else b for b in clean_bullets])

    if is_hinglish:
        return (
            f"Aapki birth chart ({asc_sign} Lagna, {moon_sign} Moon sign) ke key insights:\n\n"
            f"{bullets_str}"
        )

    return (
        f"Based on your birth chart ({asc_sign} Ascendant, {moon_sign} Moon sign):\n\n"
        f"{bullets_str}"
    )


async def _handle_chat_response(request: ChatRequest, session_id: Optional[str] = None):
    t_start = time.perf_counter()
    if session_id is None:
        session_id = request.user_id or uuid.uuid4().hex
    if not request.user_id:
        request.user_id = session_id

    # 1. Hydrate user birth profile from Neon database if request contains default or missing values
    is_default_birth = (
        getattr(request, "birth_year", 2000) == 2000
        and getattr(request, "birth_month", 1) == 1
        and getattr(request, "birth_day", 1) == 1
        and getattr(request, "birth_hour", None) is None
    )
    if is_default_birth:
        try:
            saved_db = await get_user_birth_details_from_db(
                user_or_session_id=request.user_id or session_id,
                fallback_name=getattr(request, "name", None),
            )
            if saved_db and saved_db.get("found"):
                request.birth_year = saved_db["birth_year"]
                request.birth_month = saved_db["birth_month"]
                request.birth_day = saved_db["birth_day"]
                request.birth_hour = saved_db.get("birth_hour")
                if "birth_time_known" in saved_db:
                    request.birth_time_known = saved_db["birth_time_known"]
                request.latitude = saved_db["latitude"]
                request.longitude = saved_db["longitude"]
                request.timezone = saved_db["timezone"]
                if getattr(request, "name", None) in ("Guest", "Seeker", "", None) and saved_db.get("name"):
                    request.name = saved_db["name"]
                logger.info(
                    "[USER PROFILE] Hydrated saved birth profile for '%s' in _handle_chat_response: %04d-%02d-%02d (birth_time_known=%s, hour=%s)",
                    request.name,
                    request.birth_year,
                    request.birth_month,
                    request.birth_day,
                    getattr(request, "birth_time_known", None),
                    request.birth_hour,
                )
        except Exception as db_fetch_err:
            logger.warning("[USER PROFILE] Could not fetch saved birth details from DB: %s", db_fetch_err)

    if request.user_id not in USER_SESSIONS:
        USER_SESSIONS[request.user_id] = {
            "turn_count": 1,
            "history": [],
            # Persistent user profile built up across the session
            "profile": {
                "name": request.name,
                "age": request.age,
                "gender": request.gender,
                "life_stage": request.life_stage,
                "relationship_status": request.relationship_status,
                "topics_asked": [],
                "preferred_language": "hinglish" if is_hinglish_query(request.query) else "english"
            }
        }
    else:
        USER_SESSIONS[request.user_id]["turn_count"] += 1
        if "history" not in USER_SESSIONS[request.user_id]:
            USER_SESSIONS[request.user_id]["history"] = []
        # Update profile fields if new info arrives in this request
        profile = USER_SESSIONS[request.user_id].setdefault("profile", {"topics_asked": []})
        if request.name and request.name.lower() not in ["guest", "there"]:
            profile["name"] = request.name
        if request.age:
            profile["age"] = request.age
        if request.gender:
            profile["gender"] = request.gender
        if request.life_stage:
            profile["life_stage"] = request.life_stage
        if request.relationship_status:
            profile["relationship_status"] = request.relationship_status
        # Track language preference based on the latest query
        profile["preferred_language"] = "hinglish" if is_hinglish_query(request.query) else "english"

    # Bulletproof numeric extraction with zero NoneType or KeyError risks
    safe_year = int(getattr(request, "birth_year", 2000) or 2000)
    safe_month = int(getattr(request, "birth_month", 1) or 1)
    safe_day = int(getattr(request, "birth_day", 1) or 1)
    birth_time_known, safe_hour = resolve_birth_time_state(request)
    safe_lat = float(getattr(request, "latitude", 28.6139) or 28.6139)
    safe_lon = float(getattr(request, "longitude", 77.2090) or 77.2090)
    safe_tz = float(getattr(request, "timezone", 5.5) or 5.5)

    if birth_time_known and safe_hour is not None:
        birth_seconds = round((safe_hour % 24) * 60 * 60)
        birth_hour_int, remaining_seconds = divmod(birth_seconds, 60 * 60)
        birth_minute, birth_second = divmod(remaining_seconds, 60)
    else:
        birth_hour_int, birth_minute, birth_second = None, None, 0

    birth_details = BirthDetailsRequest(
        year=safe_year,
        month=safe_month,
        day=safe_day,
        hour=birth_hour_int,
        minute=birth_minute,
        second=birth_second,
        birth_time_known=birth_time_known,
        latitude=safe_lat,
        longitude=safe_lon,
        timezone=safe_tz,
    )

    current_birth_key = (
        safe_year, safe_month, safe_day,
        birth_time_known, birth_hour_int, birth_minute, birth_second,
        round(safe_lat, 4), round(safe_lon, 4), safe_tz
    )
    previous_birth_key = USER_SESSIONS[request.user_id].get("birth_key")
    if previous_birth_key and previous_birth_key != current_birth_key:
        logger.info(
            "[PROFILE UPDATE] Birth details changed for user_id=%s. Clearing previous session conversation history.",
            request.user_id
        )
        USER_SESSIONS[request.user_id]["history"] = []
    USER_SESSIONS[request.user_id]["birth_key"] = current_birth_key
    USER_SESSIONS[request.user_id]["profile"]["birth_year"] = safe_year
    USER_SESSIONS[request.user_id]["profile"]["birth_month"] = safe_month
    USER_SESSIONS[request.user_id]["profile"]["birth_day"] = safe_day
    USER_SESSIONS[request.user_id]["profile"]["birth_hour"] = safe_hour
    USER_SESSIONS[request.user_id]["profile"]["birth_time_known"] = birth_time_known
    USER_SESSIONS[request.user_id]["profile"]["latitude"] = safe_lat
    USER_SESSIONS[request.user_id]["profile"]["longitude"] = safe_lon
    USER_SESSIONS[request.user_id]["profile"]["timezone"] = safe_tz

    # ---------------------------------------------------------------------------
    # Layer 3 Safety Boundary: Clinical medical diagnosis & death prediction refusals
    # ---------------------------------------------------------------------------
    if is_unsupported_boundary_query(request.query):
        abuse_tracker.record_safety_query(session_id, request.query)
        unsupported_text = get_unsupported_limitation_response(request.query)
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": unsupported_text})
        print_no_llm_call_report("UNSUPPORTED", "Safety boundary enforced upstream of chart/LLM")
        record_production_decision_trace(
            question=request.query, domain="health" if "disease" in request.query.lower() or "medical" in request.query.lower() else "other",
            selected_model="UNSUPPORTED", domain_confidence=1.0, intent="unsupported", resolved_intent="unsupported",
            complexity="unsupported", chart_required=False, chart_evidence=[], matched_rules=[],
            evidence_score=0.0, evidence_status="unsupported", answer_source="UNSUPPORTED", gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=1.5
        )
        return JSONResponse(content={
            "answer": label_answer_source(unsupported_text, "UNSUPPORTED"),
            "answer_mode": "UNSUPPORTED",
            "answer_source": "UNSUPPORTED",
            "intent": "unsupported",
            "detected_intents": ["safety_boundary"],
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": fallback_related_questions(["health"], request.query),
            "source": "unsupported",
        })

    # ---------------------------------------------------------------------------
    # Layer 1 Safety Guardrail: Abuse & Profanity Filtering (Session Isolated)
    # ---------------------------------------------------------------------------
    abuse_decision = abuse_tracker.check_message(session_id, request.query)
    if abuse_decision and abuse_decision.get("blocked"):
        abuse_msg = abuse_decision.get("message", TERMINATED_MESSAGE)
        is_term = abuse_decision.get("terminated", False)
        ans_mode = "TERMINATED" if is_term else "WARNING"
        ans_source = "ABUSE_LOCKOUT" if is_term else "ABUSE_WARNING"
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": abuse_msg})
        print_no_llm_call_report(ans_mode, f"Abuse guardrail enforced: strikes={abuse_decision.get('strikes')}")
        record_production_decision_trace(
            question=request.query, domain="other", selected_model="ABUSE_GUARDRAIL",
            domain_confidence=1.0, intent="abuse", resolved_intent="abuse",
            complexity="unsupported", chart_required=False, chart_evidence=[], matched_rules=[],
            evidence_score=0.0, evidence_status="unsupported", answer_source=ans_source, gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=1.5
        )
        return JSONResponse(content={
            "answer": label_answer_source(abuse_msg, "GUARDRAIL"),
            "answer_mode": ans_mode,
            "answer_source": ans_source,
            "intent": "profanity",
            "detected_intents": ["profanity"],
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": [],
            "source": "guardrail",
        })

    # ---------------------------------------------------------------------------
    # Proposal 2: Conservative Deterministic Domain Pre-Filter
    # ---------------------------------------------------------------------------
    filter_decision = check_domain_prefilter(request.query)
    if filter_decision.action == FilterAction.REJECT_OUT_OF_SCOPE:
        rejection_text = filter_decision.message or OUT_OF_SCOPE_RESPONSE
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": rejection_text})
        print_no_llm_call_report("UNSUPPORTED", f"Domain pre-filter rejection: {filter_decision.reason}")
        record_production_decision_trace(
            question=request.query, domain="other", selected_model="PREFILTER",
            domain_confidence=1.0, intent="out_of_scope", resolved_intent="out_of_scope",
            complexity="unsupported", chart_required=False, chart_evidence=[], matched_rules=[],
            evidence_score=0.0, evidence_status="unsupported", answer_source="OUT_OF_SCOPE_PREFILTER", gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=1.5
        )
        return JSONResponse(content={
            "answer": label_answer_source(rejection_text, "OUT_OF_SCOPE"),
            "answer_mode": "UNRESOLVED_INTENT",
            "answer_source": "OUT_OF_SCOPE_PREFILTER",
            "intent": "out_of_scope",
            "detected_intents": ["out_of_scope"],
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": fallback_related_questions(["general"], request.query),
            "is_unresolved": True,
            "source": "unsupported",
        })

    # Fetch API or local Swiss Ephemeris sidereal signs without blocking the event loop.
    if not birth_time_known:
        try:
            try:
                from backend.ephemeris import get_birth_date_uncertainty
                from backend.dasha_calculator import assess_dasha_uncertainty
            except ImportError:
                from ephemeris import get_birth_date_uncertainty
                from dasha_calculator import assess_dasha_uncertainty
            unc_chart = get_birth_date_uncertainty(safe_year, safe_month, safe_day, timezone_offset=safe_tz)
            dasha_unc = assess_dasha_uncertainty(
                safe_year, safe_month, safe_day, birth_time_known=False, timezone_offset=safe_tz
            )
        except Exception as unc_err:
            logger.warning("Uncertainty evaluation failed: %s", unc_err)
            unc_chart = {
                "birth_time_known": False, "ascendant": None, "houses": {}, "planets": {},
                "moon_sign": None, "moon_sign_uncertain": True, "moon_sign_candidates": [],
                "sun_sign": None, "sun_sign_uncertain": True, "nakshatra_uncertain": True,
                "starting_dasha_lord_candidates": [], "dasha_uncertain": True,
            }
            dasha_unc = {"birth_time_known": False, "dasha_uncertain": True}

        asc_sign = None
        sun_sign = unc_chart.get("sun_sign")
        moon_sign = unc_chart.get("moon_sign")
        norm_chart = {
            "birth_time_known": False,
            "ascendant": None,
            "houses": {},
            "planets": unc_chart.get("planets", {}),
            "moon_sign_uncertain": unc_chart.get("moon_sign_uncertain", True),
            "moon_sign_candidates": unc_chart.get("moon_sign_candidates", []),
            "sun_sign_uncertain": unc_chart.get("sun_sign_uncertain", True),
            "dasha_uncertain": dasha_unc.get("dasha_uncertain", True),
            "nakshatra_uncertain": dasha_unc.get("nakshatra_uncertain", True),
            "starting_dasha_lord_candidates": dasha_unc.get("starting_dasha_lord_candidates", []),
        }

        q_low_bt = request.query.lower().strip()
        is_hinglish_bt = is_hinglish_query(request.query)

        # Allow safe time-independent Moon / Sun sign lookups with explicit uncertainty check
        is_moon_lookup = any(k in q_low_bt for k in ["moon sign", "rashi", "chandra rashi", "meri rashi"]) and not any(
            k in q_low_bt for k in ["house", "dasha", "timing", "when", "kab", "shaadi", "marriage", "career", "job"]
        )
        if is_moon_lookup:
            if not unc_chart.get("moon_sign_uncertain") and moon_sign:
                ans_txt = (
                    f"Bina birth time ke bhi aapki Moon sign (Chandra Rashi) **{moon_sign}** confirm hoti hai, kyunki us din Chandra rashi nahi badla. Lekin Lagna, house placements aur exact Dasha timing ke liye birth time zaroori hai."
                    if is_hinglish_bt
                    else f"Even without your birth time, your Moon sign is **{moon_sign}** (the Moon stayed in {moon_sign} throughout your birth date). However, your Ascendant (Lagna), house placements, and exact Dasha timing cannot be determined without your birth time."
                )
                verdict_bt = "favorable"
            else:
                cands = " or ".join(unc_chart.get("moon_sign_candidates", []) or ["two adjacent signs"])
                ans_txt = (
                    f"Bina birth time ke aapki exact Moon sign confirm nahi ho sakti kyunki us din Chandra **{cands}** ke beech change ho raha tha. Sahi Moon sign, Lagna aur timing ke liye birth time zaroori hai."
                    if is_hinglish_bt
                    else f"Without your birth time, your exact Moon sign cannot be confirmed because the Moon transitioned between **{cands}** on your birth date. Exact birth time is required to confirm your Moon sign, Ascendant, and Dasha timing."
                )
                verdict_bt = "unavailable"
            USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
            USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": ans_txt})
            return JSONResponse(content={
                "answer": label_answer_source(ans_txt, "LOCAL"),
                "answer_mode": "DIRECT_FACT" if verdict_bt == "favorable" else "MISSING_BIRTH_TIME",
                "answer_source": "LOCAL",
                "birth_time_known": False,
                "verdict": verdict_bt,
                "moon_sign_uncertain": unc_chart.get("moon_sign_uncertain", True),
                "dasha_uncertain": True,
                "evidence_complete": verdict_bt == "favorable",
                "gemini_calls": 0,
                "source": "local_birth_time_guard",
            })

        # For any chart/house/timing/prediction query without birth time, refuse to fabricate
        if q_low_bt not in GREETING_KEYWORDS:
            limitation_msg = (
                "Bina birth time ke sahi Lagna, house placements, aur Dasha timing calculate nahi ki ja sakti, isliye main is par sahi timing ya prediction nahi bata sakta. Kripya apna approx ya exact birth time dein."
                if is_hinglish_bt
                else "Without your birth time (`birth_time_known: false`), I cannot determine your Ascendant (Lagna), house placements, or exact Vimshottari Dasha timing, so I cannot provide an accurate prediction for this question. Please share your birth time if available."
            )
            USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
            USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": limitation_msg})
            print_no_llm_call_report("MISSING_BIRTH_TIME", "Blocked time-dependent prediction because birth_time_known=False")
            record_production_decision_trace(
                question=request.query, domain="other", selected_model="BIRTH_TIME_GUARD",
                domain_confidence=1.0, intent="missing_birth_time", resolved_intent="missing_birth_time",
                complexity="needs_chart", chart_required=True, chart_evidence=[], matched_rules=[],
                evidence_score=0.0, evidence_status="unavailable", answer_source="BIRTH_TIME_GUARD", gemini_calls=0,
                llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=1.5
            )
            return JSONResponse(content={
                "answer": label_answer_source(limitation_msg, "BIRTH_TIME_REQUIRED"),
                "answer_mode": "MISSING_BIRTH_TIME",
                "answer_source": "BIRTH_TIME_GUARD",
                "birth_time_known": False,
                "verdict": "unavailable",
                "moon_sign_uncertain": unc_chart.get("moon_sign_uncertain", True),
                "dasha_uncertain": True,
                "evidence_complete": False,
                "gemini_calls": 0,
                "evidence_ids": [],
                "source": "birth_time_guard",
            })
    else:
        try:
            astro_features, _api_chart_data = await run_in_threadpool(
                get_chart_from_api,
                birth_details,
            )
        except Exception as e:
            logger.warning("Error obtaining chart features: %s; using local defaults", e)
            astro_features = [2, 8, 2, 10, 8, 0, 7, 0, 3, 9]
            fallback_asc_idx = astro_features[0] % 12
            _api_chart_data = {
                "statusCode": 200,
                "output": {
                    name: {
                        "zodiac_sign_name": ZODIAC_SIGNS[astro_features[i] % 12],
                        "current_sign": (astro_features[i] % 12) + 1,
                        "house_number": ((astro_features[i] % 12 - fallback_asc_idx) % 12) + 1,
                    }
                    for i, name in enumerate([
                        "Ascendant", "Sun", "Moon", "Mars", "Mercury",
                        "Jupiter", "Venus", "Saturn", "Rahu", "Ketu"
                    ])
                }
            }

        asc_sign = ZODIAC_SIGNS[int(astro_features[0]) % 12] if len(astro_features) > 0 else "Aries"
        sun_sign = ZODIAC_SIGNS[int(astro_features[1]) % 12] if len(astro_features) > 1 else "Taurus"
        moon_sign = ZODIAC_SIGNS[int(astro_features[2]) % 12] if len(astro_features) > 2 else "Gemini"
        norm_chart = normalize_api_response(_api_chart_data)
        norm_chart["birth_time_known"] = True

    # ---------------------------------------------------------------------------
    # Requirement 4: Astrological House-Related Query Handling (Bhava Karakas)
    # Only pure factual house queries (sign, lord, occupancy, basic meaning) execute here.
    # Complex multi-factor or decision queries pass through to the full router & LLM.
    # ---------------------------------------------------------------------------
    if is_house_query(request.query) and qualifies_for_direct_house_fact(request.query):
        is_hinglish_user = is_hinglish_query(request.query)
        house_res = synthesize_house_analysis(
            query=request.query,
            chart_data=norm_chart,
            is_hinglish=is_hinglish_user,
            asc_sign=asc_sign,
        )
        house_ans = house_res["answer"]
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": house_ans})
        h_target = house_res["house_num"]
        print_no_llm_call_report("HOUSE_ANALYSIS", f"Vedic House Analysis complete for house {h_target}")
        record_production_decision_trace(
            question=request.query, domain="house_analysis", selected_model="VEDIC_HOUSE_ENGINE",
            domain_confidence=1.0, intent="house_analysis", resolved_intent="house_analysis",
            complexity="simple", chart_required=True, chart_evidence=[], matched_rules=[f"BHAVA_{h_target}_ANALYSIS"],
            evidence_score=1.0, evidence_status="complete", answer_source="VEDIC_HOUSE_ENGINE", gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=1.5
        )
        return JSONResponse(content={
            "answer": label_answer_source(house_ans, "Vedic House Engine"),
            "answer_mode": "HOUSE_ANALYSIS",
            "answer_source": "VEDIC_HOUSE_ENGINE",
            "intent": "house_analysis",
            "detected_intents": ["house_analysis"],
            "house_number": h_target,
            "sanskrit_name": house_res.get("sanskrit_name"),
            "house_sign": house_res.get("sign"),
            "house_lord": house_res.get("lord"),
            "occupants": house_res.get("occupants", []),
            "evidence_complete": True,
            "gemini_calls": 0,
            "evidence_ids": [f"BHAVA_{h_target}_ANALYSIS"],
            "fallback_reason": None,
            "related_questions": [
                f"What does my {h_target}th house lord ({house_res.get('lord')}) signify?",
                f"How will upcoming transits affect my {h_target}th house?",
                "What remedies strengthen my birth chart houses?"
            ],
            "source": "house_engine",
        })

    # Proposal 3: Strict FAQ Eligibility Engine (Fast educational & definition lookup)
    # Ensure multi-domain queries never match a single static FAQ template
    try:
        from backend.qa_router import classify_multi_domain_micro_intents
    except ImportError:
        from qa_router import classify_multi_domain_micro_intents

    early_detected_intents = classify_multi_domain_micro_intents(request.query)
    is_multi_domain_query = len(early_detected_intents) > 1

    try:
        from backend.timing_engine import is_timing_query
    except ImportError:
        from timing_engine import is_timing_query

    is_timing_q = is_timing_query(request.query)
    q_low_early = request.query.lower()
    is_personal_dasha_q = any(k in q_low_early for k in ["my dasha", "what is my dasha", "my mahadasha", "my antardasha", "what is my mahadasha", "current dasha", "active dasha"])
    faq_template = match_educational_faq(request.query) if (not is_multi_domain_query and not is_timing_q and not is_personal_dasha_q) else None
    if faq_template:
        answer = format_personalized_answer(
            faq_template,
            asc_sign,
            sun_sign,
            moon_sign,
            name=request.name or "",
            hinglish=is_hinglish_query(request.query),
            query=request.query,
            astro_features=astro_features,
        )
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": answer})
        follow_ups = generate_follow_up_questions(request.query, answer)
        print_no_llm_call_report("FAQ_EDUCATIONAL", "Clean educational FAQ match (0 LLM tokens, 0 ephemeris calls)")
        record_production_decision_trace(
            question=request.query, domain="faq_educational", selected_model="FAQ_ENGINE",
            domain_confidence=1.0, intent="educational_faq", resolved_intent="educational_faq",
            complexity="faq", chart_required=False, chart_evidence=[], matched_rules=[],
            evidence_score=1.0, evidence_status="faq_verified", answer_source="FAQ_EDUCATIONAL", gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=1.0
        )
        return JSONResponse(content={
            "answer": label_answer_source(answer, "Backend"),
            "answer_mode": "FAQ",
            "answer_source": "FAQ_EDUCATIONAL",
            "intent": "educational_faq",
            "detected_intents": ["educational_faq"],
            "evidence_complete": True,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": follow_ups,
            "source": "faq",
        })

    # Phase 4 Integration: ML Router -> API -> normalize.py -> Reasoning Engine -> Answerability
    raw_indirect_intent = resolve_indirect_intent(request.query)
    internal_query = request.query
    normalized_query = normalize_hinglish(internal_query)

    # 1. ML Model Router & Intent Resolution
    try:
        from backend.router.intent import predict_intent_with_confidence
    except ImportError:
        from router.intent import predict_intent_with_confidence

    intent_res = predict_intent_with_confidence(normalized_query)
    raw_intent = intent_res.get("raw_intent", "general")
    raw_confidence = intent_res.get("raw_confidence", 0.0)
    resolved_intent = intent_res.get("resolved_intent", "general")
    resolution_reason = intent_res.get("resolution_reason", "none")

    route_info = route_question(normalized_query)
    predicted_domain = route_info.get("domain", "general")
    q_low = normalized_query.lower()
    if any(k in q_low for k in ["software engineering", "product management", "job switch", "career transition", "career path", "work situation", "profession", "move from"]):
        predicted_domain = "career"
    complexity = route_info.get("complexity", "needs_chart")
    intent = resolved_intent

    # Fallback and unhandled intent tracking: if intent classification fails or is unknown
    if resolved_intent in ("unknown", "unresolved") or raw_intent == "unknown":
        fallback_msg = "Please share an appropriate question so I can assist you better with your astrology query."
        logger.warning(
            "\n%s\n[UNRESOLVED INTENT WARNING]\n"
            "Session ID   : %s\n"
            "User Query   : %s\n"
            "Bot Response : %s\n"
            "Execution Mode: UNRESOLVED_INTENT\n"
            "Raw Intent   : %s (Confidence: %.4f)\n%s",
            "=" * 65,
            session_id,
            request.query,
            fallback_msg,
            raw_intent,
            raw_confidence,
            "=" * 65,
        )
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": fallback_msg})
        return JSONResponse(content={
            "answer": fallback_msg,
            "answer_mode": "UNRESOLVED_INTENT",
            "answer_source": "INTENT_FALLBACK",
            "intent": "unresolved_intent",
            "detected_intents": ["unresolved_intent"],
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": [
                "What is my Moon sign?",
                "What does my 7th house signify?",
                "When will I get a job promotion?"
            ],
            "is_unresolved": True,
            "source": "fallback",
        })

    try:
        dasha_data = await run_in_threadpool(fetch_dasha_details_external, birth_details)
    except Exception as error:
        logger.warning("External Dasha API lookup failed (%s); computing via local Swiss Ephemeris", error)
        try:
            try:
                from ephemeris import calculate_vimshottari_dasha_offline
            except ImportError:
                from backend.ephemeris import calculate_vimshottari_dasha_offline
            hour_float = birth_details.hour + (birth_details.minute / 60.0) + (birth_details.second / 3600.0) - birth_details.timezone
            dasha_data = calculate_vimshottari_dasha_offline(birth_details.year, birth_details.month, birth_details.day, hour_float, birth_details.latitude, birth_details.longitude)

        except Exception as local_dasha_err:
            logger.error("Local Dasha calculation failed: %s", local_dasha_err)
            dasha_data = {}

    norm_dasha = normalize_dasha_response(dasha_data) if dasha_data else {}
    dasha_hierarchy = norm_dasha.get("dasha_hierarchy", {})
    if isinstance(dasha_hierarchy, dict) and isinstance(norm_dasha, dict):
        if norm_dasha.get("current_mahadasha") and not dasha_hierarchy.get("current_mahadasha"):
            dasha_hierarchy["current_mahadasha"] = norm_dasha["current_mahadasha"]
        if norm_dasha.get("current_antardasha") and not dasha_hierarchy.get("current_antardasha"):
            dasha_hierarchy["current_antardasha"] = norm_dasha["current_antardasha"]
        if norm_dasha.get("start_date") and not dasha_hierarchy.get("start_date"):
            dasha_hierarchy["start_date"] = norm_dasha["start_date"]
        if norm_dasha.get("end_date") and not dasha_hierarchy.get("end_date"):
            dasha_hierarchy["end_date"] = norm_dasha["end_date"]


    # 2. Check for Simple Deterministic Questions (Dasha / Moon Sign / Ascendant) -> NO Gemini needed
    q_lower = normalized_query.lower()
    is_direct_dasha_q = (
        any(k in q_lower for k in ["what is my dasha", "what is my current dasha", "my current dasha", "current dasha", "my mahadasha", "what is my mahadasha", "current antardasha", "my dasha", "active dasha"])
        or (q_lower.strip("?.!") in ["my current dasha", "what is my dasha", "my dasha"])
    ) and not any(ck in q_lower for ck in ["career", "job", "work", "move from", "transition", "should i", "marriage", "marry", "finance", "relate", "house", "5th", "how does"])

    if is_direct_dasha_q and resolved_intent != "multi_domain":
        try:
            from backend.dasha_calculator import resolve_safe_user_dasha_profile
        except ImportError:
            from dasha_calculator import resolve_safe_user_dasha_profile

        safe_prof = resolve_safe_user_dasha_profile({
            "ascendant_sign": asc_sign,
            "moon_sign": moon_sign,
            "sun_sign": sun_sign,
            "mahadasha": norm_dasha.get("current_mahadasha") or dasha_hierarchy.get("current_mahadasha"),
            "antardasha": norm_dasha.get("current_antardasha") or dasha_hierarchy.get("current_antardasha")
        }, chart_data=norm_chart)
        mah = safe_prof.get("mahadasha", "Jupiter")
        ant = safe_prof.get("antardasha", "Mercury")
        dasha_ans = (
            f"Aapka current Mahadasha {mah} aur Antardasha {ant} hai."
            if is_hinglish_query(request.query) else
            f"Your current Mahadasha is {mah} and current Antardasha is {ant}."
        )
        try:
            from backend.response_formatter import append_calculation_footer
        except ImportError:
            from response_formatter import append_calculation_footer

        dasha_ans = append_calculation_footer(
            dasha_ans,
            domain="dasha",
            intent="dasha",
            engine="FreeAstrologyAPI_VimshottariEngine",
            details={"dasha_label": f"{mah}/{ant}"}
        )
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": dasha_ans})
        print_no_llm_call_report("LOCAL", "Direct Dasha API calculation complete")
        record_production_decision_trace(
            question=request.query, domain=predicted_domain, selected_model="DIRECT",
            domain_confidence=raw_confidence, intent=raw_intent, resolved_intent=resolved_intent,
            complexity="simple", chart_required=True, chart_evidence=[], matched_rules=["DIRECT_DASHA_LOOKUP"],
            evidence_score=1.0, evidence_status="complete", answer_source="LOCAL", gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=2.0
        )
        return JSONResponse(content={
            "answer": label_answer_source(dasha_ans, "Deterministic API"),
            "answer_mode": "DIRECT",
            "answer_source": "LOCAL",
            "intent": resolved_intent,
            "detected_intents": ["dasha"],
            "evidence_complete": True,
            "gemini_calls": 0,
            "evidence_ids": ["DIRECT_DASHA_LOOKUP"],
            "fallback_reason": None,
            "related_questions": fallback_related_questions([predicted_domain], request.query),
            "source": "deterministic_api",
        })

    # 2b. Multi-Domain & Micro-Intent Hybrid Synthesis / Timing Engine Intercept
    try:
        from backend.qa_router import (
            classify_multi_domain_micro_intents,
            execute_multidomain_hybrid_synthesis,
            is_career_timing_query,
            is_timing_query,
            handle_timing_query
        )
        from backend.dasha_calculator import format_career_timing_response
    except ImportError:
        from qa_router import (
            classify_multi_domain_micro_intents,
            execute_multidomain_hybrid_synthesis,
            is_career_timing_query,
            is_timing_query,
            handle_timing_query
        )
        from dasha_calculator import format_career_timing_response

    detected_micro_intents = classify_multi_domain_micro_intents(normalized_query)

    # Session birth dictionary for precision planetary & transit calculations
    session_birth = {
        "birth_year": request.birth_year,
        "birth_month": request.birth_month,
        "birth_day": request.birth_day,
        "birth_hour": request.birth_hour,
        "latitude": request.latitude,
        "longitude": request.longitude,
        "timezone": request.timezone,
    }

    # Path A: Multi-Domain Composite Query (Aggregated Local Retrieval + LLM Refiner)
    if len(detected_micro_intents) > 1:
        load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
        current_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        g_client = genai.Client(api_key=current_key) if current_key else gemini_client

        try:
            from backend.dasha_calculator import resolve_safe_user_dasha_profile
        except ImportError:
            from dasha_calculator import resolve_safe_user_dasha_profile

        md_profile = resolve_safe_user_dasha_profile({
            "ascendant_sign": asc_sign,
            "moon_sign": moon_sign,
            "sun_sign": sun_sign,
            "mahadasha": norm_dasha.get("current_mahadasha") or dasha_hierarchy.get("current_mahadasha"),
            "antardasha": norm_dasha.get("current_antardasha") or dasha_hierarchy.get("current_antardasha"),
            "pratyantardasha": dasha_hierarchy.get("current_pratyantardasha"),
            "dasha_start_date": norm_dasha.get("start_date"),
            "dasha_end_date": norm_dasha.get("end_date"),
            "session_birth_data": session_birth,
            "chart_data": norm_chart,
        }, chart_data=norm_chart)

        hybrid_res = await execute_multidomain_hybrid_synthesis(
            query=request.query,
            detected_intents=detected_micro_intents,
            user_profile=md_profile,
            qa_db=QA_DATABASE,
            session_id=request.user_id,
            custom_gemini_client=g_client,
            is_hinglish=is_hinglish_query(request.query)
        )

        ans_text = hybrid_res["answer"]
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": ans_text})

        llm_calls = hybrid_res.get("llm_calls", 0)
        inp_tokens = hybrid_res.get("input_tokens", 0)
        out_tokens = hybrid_res.get("output_tokens", 0)
        tot_tokens = hybrid_res.get("total_tokens", 0)
        lat_ms = hybrid_res.get("latency_ms", 18.0)
        used_model = hybrid_res.get("model_name") or "gemini-3.5-flash-lite"

        call_records = []
        if llm_calls > 0:
            call_rec = print_llm_call_report(
                call_number=1,
                purpose="LOCAL_DATABASE_PLUS_LLM_MULTI_DOMAIN",
                model_name=used_model,
                input_tokens=inp_tokens,
                output_tokens=out_tokens,
                evidence_sent=detected_micro_intents,
                latency_ms=lat_ms
            )
            call_records.append(call_rec)
            print_request_total_report(call_records, lat_ms)
            print_evidence_observability_report(
                question=request.query, domain="multi_domain", intent="multi_domain",
                answer_source="HYBRID_SYNTHESIS",
                api_calls=1, local_rules=len(detected_micro_intents),
                gemini_calls=llm_calls if "gemini" in used_model.lower() else 0,
                input_tokens=inp_tokens,
                output_tokens=out_tokens,
                required_evidence=detected_micro_intents,
                available_evidence=detected_micro_intents,
                missing_evidence=[],
                evidence_status="COMPLETE",
                domain_match=True, intent_match=True, exact_rule_match=True, rule_coverage_score=1.0,
                answer_mode="MULTI_DOMAIN"
            )
        else:
            print_no_llm_call_report("HYBRID_SYNTHESIS", f"Multi-Domain Hybrid Synthesis local fallback (LLM offline): {detected_micro_intents}")

        record_production_decision_trace(
            question=request.query, domain="multi_domain", selected_model=used_model if llm_calls > 0 else "LOCAL_FALLBACK",
            domain_confidence=raw_confidence, intent="multi_domain", resolved_intent="multi_domain",
            complexity="complex", chart_required=True, chart_evidence=[], matched_rules=detected_micro_intents,
            evidence_score=1.0, evidence_status="complete", answer_source="HYBRID_SYNTHESIS",
            gemini_calls=llm_calls,
            llm_input_tokens=inp_tokens, llm_output_tokens=out_tokens, llm_total_tokens=tot_tokens,
            llm_call_details=call_records, latency_ms=lat_ms
        )
        return JSONResponse(content={
            "answer": label_answer_source(ans_text, "Hybrid Synthesis", model_name=used_model if llm_calls > 0 else None),
            "answer_mode": "MULTI_DOMAIN",
            "answer_source": "HYBRID_SYNTHESIS",
            "intent": "multi_domain",
            "detected_intents": detected_micro_intents,
            "evidence_complete": True,
            "gemini_calls": llm_calls,
            "input_tokens": inp_tokens,
            "output_tokens": out_tokens,
            "total_tokens": tot_tokens,
            "remaining_query_tokens": hybrid_res.get("remaining_query_tokens", max(0, 400 - tot_tokens)),
            "remaining_model_tokens": hybrid_res.get("remaining_model_tokens", 0),
            "model_token_status": hybrid_res.get("all_models_token_status", {}),
            "evidence_ids": detected_micro_intents,
            "fallback_reason": None,
            "related_questions": fallback_related_questions(["career", "finance"], request.query),
            "source": "multi_domain_hybrid_synthesis",
        })

    # Path B: Time-Sensitive / Timing Engine Query ("When will my career stabilize?", "When is the right time for a job change?", etc.)
    if is_timing_query(normalized_query):
        load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
        current_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        g_client = genai.Client(api_key=current_key) if current_key else gemini_client

        user_prof_for_timing = {
            "ascendant_sign": asc_sign,
            "moon_sign": moon_sign,
            "sun_sign": sun_sign,
            "mahadasha": norm_dasha.get("current_mahadasha") or dasha_hierarchy.get("current_mahadasha"),
            "antardasha": norm_dasha.get("current_antardasha") or dasha_hierarchy.get("current_antardasha"),
            "pratyantardasha": dasha_hierarchy.get("current_pratyantardasha"),
            "dasha_start_date": norm_dasha.get("start_date"),
            "dasha_end_date": norm_dasha.get("end_date"),
            "session_birth_data": session_birth,
            "chart_data": norm_chart,
        }

        timing_res = await handle_timing_query(
            query=request.query,
            user_profile=user_prof_for_timing,
            session_birth_data=session_birth,
            chart_data=norm_chart,
            session_id=request.user_id,
            custom_gemini_client=g_client,
            is_hinglish=is_hinglish_query(request.query)
        )

        ans_text = timing_res["answer"]
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": ans_text})
        
        t_inp = timing_res.get("input_tokens", 0)
        t_out = timing_res.get("output_tokens", 0)
        t_tot = timing_res.get("total_tokens", 0)
        t_model = timing_res.get("model_name") or "gemini-3.5-flash-lite"
        has_llm = bool(timing_res.get("model_name") and t_tot > 0)
        call_records = []
        if has_llm:
            call_rec = print_llm_call_report(
                call_number=1,
                purpose="LOCAL_DATABASE_PLUS_LLM_TIMING",
                model_name=t_model,
                input_tokens=t_inp,
                output_tokens=t_out,
                evidence_sent=["TIMING_DASHA_GOCHAR_ANALYSIS", f"domain_{timing_res.get('domain', 'career')}"],
                latency_ms=12.0
            )
            call_records.append(call_rec)
            print_request_total_report(call_records, 12.0)
            print_evidence_observability_report(
                question=request.query, domain=timing_res.get("domain", "career"), intent="timing_window",
                answer_source="HYBRID",
                api_calls=1, local_rules=1,
                gemini_calls=1,
                input_tokens=t_inp,
                output_tokens=t_out,
                required_evidence=["TIMING_DASHA_GOCHAR_ANALYSIS"],
                available_evidence=["TIMING_DASHA_GOCHAR_ANALYSIS"],
                missing_evidence=[],
                evidence_status="COMPLETE",
                domain_match=True, intent_match=True, exact_rule_match=True, rule_coverage_score=1.0,
                answer_mode="TIMING_WINDOW"
            )
        else:
            print_no_llm_call_report("TIMING_ENGINE", f"Transit window analysis complete for domain {timing_res.get('domain')}")

        record_production_decision_trace(
            question=request.query, domain=timing_res.get("domain", "career"), selected_model=t_model,
            domain_confidence=raw_confidence, intent="timing_window", resolved_intent="timing_window",
            complexity="complex", chart_required=True, chart_evidence=[], matched_rules=["TIMING_DASHA_GOCHAR_ANALYSIS"],
            evidence_score=1.0, evidence_status="complete", answer_source="HYBRID" if has_llm else "TIMING_ENGINE", gemini_calls=1 if has_llm else 0,
            llm_input_tokens=t_inp, llm_output_tokens=t_out, llm_total_tokens=t_tot, llm_call_details=call_records, latency_ms=12.0
        )
        return JSONResponse(content={
            "answer": label_answer_source(ans_text, "Timing Engine", model_name=t_model),
            "answer_mode": "TIMING_WINDOW",
            "intent": f"{timing_res.get('domain', 'general')}_timing" if timing_res.get("domain") in ["career", "marriage", "finance", "property", "travel"] else "timing_window",
            "detected_intents": [
                f"{timing_res.get('domain', 'general')}_timing" if timing_res.get("domain") in ["career", "marriage", "finance", "property", "travel"] else "timing_window"
            ],
            "domain": timing_res.get("domain", "career"),
            "timing_window": timing_res.get("timing_window"),
            "active_dasha": timing_res.get("active_dasha"),
            "attribution_badge": timing_res.get("attribution_badge"),
            "evidence_complete": True,
            "gemini_calls": 1,
            "input_tokens": t_inp,
            "output_tokens": t_out,
            "total_tokens": t_tot,
            "remaining_query_tokens": timing_res.get("remaining_query_tokens", max(0, 400 - t_tot)),
            "remaining_model_tokens": timing_res.get("remaining_model_tokens", 0),
            "model_token_status": timing_res.get("model_token_status", {}),
            "evidence_ids": ["TIMING_DASHA_GOCHAR_ANALYSIS"],
            "fallback_reason": None,
            "related_questions": fallback_related_questions([timing_res.get("domain", "career")], request.query),
            "source": "timing_engine",
        })

    # 3. Normalize API Chart Data & Execute Reasoning Engine
    norm_chart = normalize_api_response(_api_chart_data)

    # 3b. HIGHEST PRIORITY FACT PATH (Pillar 1 Authority: FreeAstrologyAPI)
    strat_contract = get_question_strategy(resolved_intent, normalized_query)
    required_ev_keys = strat_contract.get("required_evidence", [])
    ev_audit = evaluate_evidence_availability(required_ev_keys, norm_chart, norm_dasha)

    direct_fact = None
    # Semantic Intent Analysis & Capability Gate Evaluation across all 12 houses (1..12)
    semantic_profile = None
    cap_decision = None
    if analyze_query_intent and evaluate_capability:
        try:
            semantic_profile = analyze_query_intent(normalized_query)
            cap_decision = evaluate_capability(
                intent_profile=semantic_profile,
                chart_data=norm_chart,
                dasha_hierarchy=dasha_hierarchy
            )
        except Exception as gate_err:
            logger.warning("Capability gate evaluation failed: %s", gate_err)

    if cap_decision and cap_decision.path == ExecutionPath.LOCAL_DIRECT_FACT and cap_decision.direct_answer:
        direct_fact = cap_decision.direct_answer
    elif is_direct_fact_query(normalized_query):
        direct_fact = extract_direct_fact(normalized_query, norm_chart, norm_dasha)
    if direct_fact:
        ans_text = direct_fact["answer"]
        USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
        USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": ans_text})
        print_evidence_observability_report(
            question=request.query, domain=predicted_domain, intent=resolved_intent,
            answer_source="DIRECT_API", api_calls=1, local_rules=0, gemini_calls=0,
            input_tokens=0, output_tokens=0,
            required_evidence=ev_audit["required_evidence"],
            available_evidence=ev_audit["available_evidence"],
            missing_evidence=ev_audit["missing_evidence"],
            evidence_status=ev_audit["evidence_status"]
        )
        record_production_decision_trace(
            question=request.query, domain=predicted_domain, selected_model="DIRECT",
            domain_confidence=raw_confidence, intent=raw_intent, resolved_intent=resolved_intent,
            complexity="simple", chart_required=True, chart_evidence=[], matched_rules=["DIRECT_FACT_LOOKUP"],
            evidence_score=1.0, evidence_status="complete", answer_source="LOCAL", gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=2.0
        )
        return JSONResponse(content={
            "answer": label_answer_source(ans_text, "DIRECT"),
            "answer_mode": "DIRECT",
            "answer_source": "LOCAL",
            "intent": resolved_intent,
            "detected_intents": ["direct_fact"],
            "evidence_complete": True,
            "gemini_calls": 0,
            "evidence_ids": ["DIRECT_FACT_LOOKUP"],
            "fallback_reason": None,
            "related_questions": fallback_related_questions([predicted_domain], request.query),
            "source": "direct_fact_engine",
        })

    stage8_result = execute_full_deterministic_pipeline(norm_chart)

    # 4. Stage 8.24 — Build Structured Interpretation (interpretation.py)
    domain_rule_analyses = {
        "career": stage8_result.get("stage_8_15_career_rules", {}),
        "marriage": stage8_result.get("stage_8_16_marriage_rules", {}),
        "finance": stage8_result.get("stage_8_17_finance_rules", {}),
        "education": stage8_result.get("stage_8_18_education_rules", {}),
        "property": stage8_result.get("stage_8_19_property_rules", {}),
    }
    interp_analysis = build_interpretation_analysis(
        domain_rule_analyses=domain_rule_analyses,
        stage_8_20_dasha_timing=stage8_result.get("stage_8_20_dasha_timing", {}),
        stage_8_21_transit_timing=stage8_result.get("stage_8_21_transit_timing", {}),
    )

    # Master Mode Selector & Rule Coverage Evaluation
    target_dom = predicted_domain.lower() if predicted_domain else "general"
    matched_rules_list = []
    if target_dom in domain_rule_analyses:
        r_ana = domain_rule_analyses[target_dom]
        matched_rules_list = [r for r in r_ana.get("rules", []) if r.get("matched")]

    cov_eval = evaluate_rule_coverage(
        question=normalized_query,
        domain=predicted_domain,
        intent=resolved_intent,
        structured_evidence=interp_analysis,
        matched_rules=matched_rules_list
    )

    mode_info = select_answer_mode(
        domain=target_dom,
        intent=resolved_intent,
        question=normalized_query,
        matched_rules=matched_rules_list,
        is_faq=(faq_template is not None),
        structured_evidence=interp_analysis,
        evidence_status=ev_audit.get("evidence_status", "COMPLETE")
    )

    ans_src = mode_info.get("answer_source", "UNRESOLVED")

    # TIER 1: UNSUPPORTED BOUNDARY
    if ans_src == "UNSUPPORTED" or mode_info.get("mode") == "UNSUPPORTED":
        unsupported_text = get_unsupported_limitation_response(request.query)
        print_no_llm_call_report("UNSUPPORTED", "Out of domain / unsupported query boundary enforced")
        print_evidence_observability_report(
            question=request.query, domain=predicted_domain, intent=resolved_intent,
            answer_source="UNSUPPORTED", api_calls=0, local_rules=0, gemini_calls=0,
            input_tokens=0, output_tokens=0,
            required_evidence=ev_audit.get("required_evidence", []),
            available_evidence=ev_audit.get("available_evidence", []),
            missing_evidence=ev_audit.get("missing_evidence", []),
            evidence_status="UNSUPPORTED",
            domain_match=cov_eval.get("domain_match", False),
            intent_match=cov_eval.get("intent_match", False),
            exact_rule_match=False,
            rule_coverage_score=0.0
        )
        record_production_decision_trace(
            question=request.query, domain=predicted_domain, selected_model="UNSUPPORTED",
            domain_confidence=raw_confidence, intent=raw_intent, resolved_intent=resolved_intent,
            complexity="unsupported", chart_required=False, chart_evidence=[], matched_rules=[],
            evidence_score=0.0, evidence_status="unsupported", answer_source="UNSUPPORTED", gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=1.5
        )
        return JSONResponse(content={
            "answer": label_answer_source(unsupported_text, "UNSUPPORTED"),
            "answer_mode": "UNSUPPORTED",
            "answer_source": "UNSUPPORTED",
            "intent": resolved_intent,
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "fallback_reason": mode_info.get("fallback_reason"),
            "related_questions": [],
            "source": "unsupported_guard"
        })

    # TIER 4: MISSING EVIDENCE (UNRESOLVED)
    if ans_src == "UNRESOLVED":
        unresolved_text = (
            "I can analyze this, but the chart evidence required for this question is currently unavailable. "
            "Please provide or update the required birth details so the calculation can be completed."
        )
        print_no_llm_call_report("UNRESOLVED", "Required chart evidence missing")
        print_evidence_observability_report(
            question=request.query, domain=predicted_domain, intent=resolved_intent,
            answer_source="UNRESOLVED", api_calls=0, local_rules=0, gemini_calls=0,
            input_tokens=0, output_tokens=0,
            required_evidence=ev_audit.get("required_evidence", []),
            available_evidence=ev_audit.get("available_evidence", []),
            missing_evidence=ev_audit.get("missing_evidence", []),
            evidence_status="UNRESOLVED",
            domain_match=cov_eval.get("domain_match", True),
            intent_match=cov_eval.get("intent_match", True),
            exact_rule_match=False,
            rule_coverage_score=0.0
        )
        record_production_decision_trace(
            question=request.query, domain=predicted_domain, selected_model="UNRESOLVED",
            domain_confidence=raw_confidence, intent=raw_intent, resolved_intent=resolved_intent,
            complexity="unresolved", chart_required=True, chart_evidence=[], matched_rules=[],
            evidence_score=0.0, evidence_status="unresolved", answer_source="UNRESOLVED", gemini_calls=0,
            llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=1.5
        )
        return JSONResponse(content={
            "answer": label_answer_source(unresolved_text, "UNRESOLVED"),
            "answer_mode": "UNRESOLVED",
            "answer_source": "UNRESOLVED",
            "intent": resolved_intent,
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "fallback_reason": mode_info.get("fallback_reason"),
            "related_questions": [],
            "source": "missing_evidence_guard"
        })

    # 5. Multi-Domain Local Synthesis (Pillar 5 Local Synthesizer: gemini_calls = 0)
    is_multi_domain_route = (
        resolved_intent in ["multi_domain", "dasha_career_interaction", "dasha_marriage_interaction"]
        or "multi_domain" in resolution_reason
        or (cov_eval.get("exact_rule_match") and (predicted_domain == "multi_domain" or resolved_intent == "multi_domain"))
    ) and cov_eval.get("exact_rule_match", False)

    if is_multi_domain_route:
        target_dom = "career" if any(k in q_lower for k in ["career", "job", "work"]) else predicted_domain
        detected_doms = []
        try:
            from backend.router.intent import extract_context_features
            q_feats = extract_context_features(request.query)
            detected_doms = q_feats.get("detected_domains", [])
        except Exception:
            detected_doms = []

        decomp_res = decompose_and_synthesize_multidomain(
            query=request.query,
            target_domain=target_dom,
            dasha_hierarchy=dasha_hierarchy,
            asc_sign=asc_sign,
            moon_sign=moon_sign,
            sun_sign=sun_sign,
            is_hinglish=is_hinglish_query(request.query),
            stage8_result=stage8_result,
            detected_domains=detected_doms,
            norm_chart=norm_chart
        )
        merged_answer = decomp_res["answer"]
        try:
            from backend.response_formatter import append_calculation_footer
        except ImportError:
            from response_formatter import append_calculation_footer
        merged_answer = append_calculation_footer(
            merged_answer,
            domain=target_dom,
            intent=resolved_intent,
            engine="SwissEphemeris_VimshottariEngine"
        )

        try:
            from backend.reasoning.quality_gate import evaluate_answer_quality
            q_gate_multi = evaluate_answer_quality(
                question=request.query,
                domain=target_dom,
                intent=resolved_intent,
                answer_text=merged_answer,
                detected_domains=detected_doms
            )
        except Exception:
            q_gate_multi = None

        if q_gate_multi and q_gate_multi.recommended_action == "FALLBACK_GEMINI":
            pass
        else:
            USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
            USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": merged_answer})
            follow_ups = generate_follow_up_questions(request.query, merged_answer, domain=target_dom)
            print_evidence_observability_report(
                question=request.query, domain=target_dom, intent=resolved_intent,
                answer_source="LOCAL", api_calls=1, local_rules=len(matched_rules_list), gemini_calls=0,
                input_tokens=0, output_tokens=0,
                required_evidence=ev_audit["required_evidence"],
                available_evidence=ev_audit["available_evidence"],
                missing_evidence=ev_audit["missing_evidence"],
                evidence_status=ev_audit["evidence_status"],
                domain_match=True, intent_match=True, exact_rule_match=True, rule_coverage_score=1.0
            )
            record_production_decision_trace(
                question=request.query, domain=target_dom, selected_model="V3",
                domain_confidence=raw_confidence, intent=raw_intent, resolved_intent=resolved_intent,
                complexity="multi_domain", chart_required=True, chart_evidence=[], matched_rules=["MULTI_DOMAIN_RULE_MERGER"],
                evidence_score=1.0, evidence_status="complete", answer_source="LOCAL", gemini_calls=0,
                llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=12.0,
                local_answer_quality={
                    "correct_domain": q_gate_multi.has_domain_coverage if q_gate_multi else True,
                    "correct_intent": True,
                    "correct_chart_data": q_gate_multi.has_required_entities if q_gate_multi else True,
                    "correct_rule": True,
                    "correct_interpretation": q_gate_multi.is_pass if q_gate_multi else True,
                    "no_unsupported_claim": q_gate_multi.has_no_unsupported_claims if q_gate_multi else True,
                    "addresses_question": q_gate_multi.addresses_question if q_gate_multi else True
                }
            )
            return JSONResponse(content={
                "answer": label_answer_source(merged_answer, "RULE_BASED"),
                "answer_mode": "RULE_BASED",
                "answer_source": "LOCAL",
                "intent": resolved_intent,
                "detected_intents": detected_doms or ["multi_domain"],
                "evidence_complete": True,
                "gemini_calls": 0,
                "evidence_ids": mode_info.get("evidence_ids", []),
                "fallback_reason": None,
                "related_questions": follow_ups,
                "source": "deterministic_reasoning",
            })

    # TIER 2: LOCAL DETERMINISTIC ANSWER (Single-Domain Exact Rule Coverage Matched)
    is_answerable, relevant_evidence = check_intent_evidence_relevance(
        domain=predicted_domain,
        intent=intent,
        interp_analysis=interp_analysis,
    )

    if ans_src == "LOCAL" and is_answerable and cov_eval.get("exact_rule_match"):
        try:
            local_answer = format_local_interpretation_answer(
                domain=predicted_domain,
                intent=intent,
                evidence=relevant_evidence,
                asc_sign=asc_sign,
                sun_sign=sun_sign,
                moon_sign=moon_sign,
                is_hinglish=is_hinglish_query(request.query),
                question=request.query,
                norm_chart=norm_chart,
                stage8_result=stage8_result,
                dasha_hierarchy=dasha_hierarchy
            )
            try:
                from backend.response_formatter import append_calculation_footer
            except ImportError:
                from response_formatter import append_calculation_footer
            local_answer = append_calculation_footer(
                local_answer,
                domain=predicted_domain,
                intent=intent,
                engine="SwissEphemeris_VimshottariEngine"
            )

            try:
                from backend.reasoning.quality_gate import evaluate_answer_quality
                q_gate = evaluate_answer_quality(
                    question=request.query,
                    domain=predicted_domain,
                    intent=intent,
                    answer_text=local_answer,
                    matched_rules=relevant_evidence
                )
            except Exception:
                q_gate = None

            if q_gate and q_gate.recommended_action == "FALLBACK_GEMINI":
                pass
            else:
                USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
                USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": local_answer})

                follow_ups = generate_follow_up_questions(request.query, local_answer, domain=predicted_domain)
                print_evidence_observability_report(
                    question=request.query, domain=predicted_domain, intent=resolved_intent,
                    answer_source="LOCAL", api_calls=1, local_rules=len(relevant_evidence), gemini_calls=0,
                    input_tokens=0, output_tokens=0,
                    required_evidence=ev_audit["required_evidence"],
                    available_evidence=ev_audit["available_evidence"],
                    missing_evidence=ev_audit["missing_evidence"],
                    evidence_status=ev_audit["evidence_status"],
                    domain_match=cov_eval.get("domain_match", True),
                    intent_match=cov_eval.get("intent_match", True),
                    exact_rule_match=True,
                    rule_coverage_score=1.0
                )
                record_production_decision_trace(
                    question=request.query, domain=predicted_domain, selected_model="V3",
                    domain_confidence=raw_confidence, intent=raw_intent, resolved_intent=resolved_intent,
                    complexity=complexity, chart_required=True, chart_evidence=[], matched_rules=mode_info.get("evidence_ids", []),
                    evidence_score=1.0, evidence_status="complete", answer_source="LOCAL", gemini_calls=0,
                    llm_input_tokens=0, llm_output_tokens=0, llm_total_tokens=0, llm_call_details=[], latency_ms=15.0,
                    local_answer_quality={
                        "correct_domain": q_gate.has_domain_coverage if q_gate else True,
                        "correct_intent": True,
                        "correct_chart_data": q_gate.has_required_entities if q_gate else True,
                        "correct_rule": True,
                        "correct_interpretation": q_gate.is_pass if q_gate else True,
                        "no_unsupported_claim": q_gate.has_no_unsupported_claims if q_gate else True,
                        "addresses_question": q_gate.addresses_question if q_gate else True
                    }
                )
                return JSONResponse(content={
                    "answer": label_answer_source(local_answer, "RULE_BASED"),
                    "answer_mode": "RULE_BASED",
                    "answer_source": "LOCAL",
                    "intent": resolved_intent,
                    "detected_intents": [resolved_intent],
                    "evidence_complete": True,
                    "gemini_calls": 0,
                    "evidence_ids": mode_info.get("evidence_ids", []),
                    "fallback_reason": None,
                    "related_questions": follow_ups,
                    "source": "deterministic_reasoning",
                })
        except Exception as format_err:
            logger.error("[INTEGRATION ERROR] Local Interpretation Formatter failed: %s", format_err, exc_info=True)
            return JSONResponse(
                status_code=500,
                content={
                    "error": "Integration Error: Local interpretation formatting failed.",
                    "detail": str(format_err)
                }
            )

    # 7. Evidence Unavailable -> Fallback to Gemini
    logger.info(
        "\n[DECISION LOG]\n"
        "QUESTION: %s\n"
        "RAW INTENT: %s (Conf: %.4f)\n"
        "RESOLVED INTENT: %s (%s)\n"
        "DOMAIN: %s\n"
        "COMPLEXITY: %s\n"
        "DATA REQUIRED: Natal Chart & Planetary Placements\n"
        "API CALLED: FreeAstrologyAPI / Prokerala\n"
        "REASONING EXECUTED: True\n"
        "EVIDENCE GENERATED: 0 relevant rules for intent\n"
        "LOCAL ANSWERABLE: False\n"
        "GEMINI CALLED: True\n"
        "FINAL SOURCE: llm",
        request.query, raw_intent, raw_confidence, resolved_intent, resolution_reason,
        predicted_domain, complexity
    )

    multi_domain = stage8_result.get("stage_8_22_multi_domain", {})
    relevant_domains = multi_domain.get("relevant_domains", [])

    query_domains = infer_query_domains(
        internal_query,
        predicted_domain,
        include_semantic_fallback=False,
    )

    session_profile = USER_SESSIONS[request.user_id].get("profile", {})
    topics = session_profile.setdefault("topics_asked", [])
    for resolved_topic in query_domains:
        if resolved_topic not in ("general", "", None) and resolved_topic not in topics:
            topics.append(resolved_topic)

    # Mode 3: LLM_ASSISTED (Micro Protocol & Ultra-Lean Renderer)
    tier_name, max_out_tokens, word_limit_str = select_renderer_tier(
        request.query,
        intent=resolved_intent,
        complexity=complexity
    )
    compact_evidence_pkg = build_compact_evidence_package(
        domain=predicted_domain,
        intent=resolved_intent,
        chart_data=norm_chart,
        matched_rules=matched_rules_list,
        dasha_hierarchy=norm_dasha,
        question=request.query
    )
    llm_prompt_text, est_tokens = format_llm_assisted_prompt(request.query, compact_evidence_pkg)
    system_instruction = get_renderer_system_instruction(word_limit_str, is_hinglish=is_hinglish_query(request.query))

    load_dotenv(os.path.join(BASE_DIR, ".env"), override=True)
    current_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=current_key) if current_key else gemini_client
    if client is None:
        return JSONResponse(content=backend_error_payload(request.query))

    async def async_stream_generator():
        req_start_time = time.time()
        call_records = []
        attempt_chunks = []
        active_provider = "gemini"
        active_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        final_meta = {}

        try:
            router_gen = stream_cascading_router(
                prompt=llm_prompt_text,
                system_prompt=system_instruction,
                max_output_tokens=max_out_tokens,
                temperature=0.2,
                session_id=request.user_id,
                custom_gemini_client=client,
            )

            is_hybrid = bool(matched_rules_list) or mode_info.get("mode") == "LLM_ASSISTED"
            prefix_sent = False
            prefix_badge = f"[Local Database + LLM: {active_model}]\n\n" if is_hybrid else f"[LLM: {active_model}]\n\n"

            async for chunk_text, meta in router_gen:
                if meta:
                    final_meta = meta
                    if meta.get("provider"):
                        active_provider = meta.get("provider")
                    if meta.get("model"):
                        active_model = meta.get("model")
                if not prefix_sent:
                    prefix_badge = f"[Local Database + LLM: {active_model}]\n\n" if is_hybrid else f"[LLM: {active_model}]\n\n"
                    yield prefix_badge
                    prefix_sent = True
                if chunk_text:
                    attempt_chunks.append(chunk_text)
                    yield chunk_text

            raw_text = "".join(attempt_chunks).strip()
            full_text = trim_to_last_sentence(raw_text)
            if prefix_sent:
                full_text = f"{prefix_badge}{full_text}"
            total_req_latency = (time.time() - req_start_time) * 1000

            inp_tok = est_tokens
            out_tok = estimate_tokens(full_text)
            evidence_rule_ids = [r.get("rule_id", "") for r in matched_rules_list if r.get("matched")]

            call_rec = print_llm_call_report(
                call_number=1,
                purpose="LOCAL_DATABASE_PLUS_LLM_ASSISTED" if is_hybrid else "ONLY_LLM_FALLBACK",
                model_name=active_model,
                input_tokens=inp_tok,
                output_tokens=out_tok,
                evidence_sent=evidence_rule_ids or ["natal_chart_evidence"],
                latency_ms=total_req_latency
            )
            call_records.append(call_rec)

            final_src = "LOCAL_DATABASE_PLUS_LLM" if is_hybrid else mode_info.get("answer_source", "EVIDENCE_GROUNDED_LLM")
            print_request_total_report(call_records, total_req_latency)
            print_evidence_observability_report(
                question=request.query, domain=predicted_domain, intent=resolved_intent,
                answer_source=final_src,
                api_calls=1, local_rules=len(matched_rules_list), gemini_calls=1 if active_provider == "gemini" else 0,
                input_tokens=inp_tok,
                output_tokens=out_tok,
                required_evidence=ev_audit["required_evidence"],
                available_evidence=ev_audit["available_evidence"],
                missing_evidence=ev_audit["missing_evidence"],
                evidence_status=ev_audit["evidence_status"],
                domain_match=cov_eval.get("domain_match", True),
                intent_match=cov_eval.get("intent_match", True),
                exact_rule_match=cov_eval.get("exact_rule_match", False),
                rule_coverage_score=cov_eval.get("rule_coverage_score", 0.0)
            )

            record_production_decision_trace(
                question=request.query,
                domain=predicted_domain,
                selected_model=f"{active_provider}:{active_model}",
                domain_confidence=raw_confidence,
                intent=raw_intent,
                resolved_intent=resolved_intent,
                complexity=complexity,
                chart_required=True,
                chart_evidence=stage8_result.get("stage_8_14_evidence_matrix", {}).get("evidence_summary", []),
                matched_rules=evidence_rule_ids,
                evidence_score=1.0,
                evidence_status="complete",
                answer_source=final_src,
                gemini_calls=1 if active_provider == "gemini" else 0,
                llm_input_tokens=inp_tok,
                llm_output_tokens=out_tok,
                llm_total_tokens=inp_tok + out_tok,
                llm_call_details=call_records,
                latency_ms=total_req_latency
            )

            try:
                try:
                    from backend.answer_synthesizer import (
                        record_model_tokens,
                        get_model_remaining_tokens,
                        get_all_models_token_status,
                        print_terminal_token_report,
                    )
                except ImportError:
                    from answer_synthesizer import (
                        record_model_tokens,
                        get_model_remaining_tokens,
                        get_all_models_token_status,
                        print_terminal_token_report,
                    )
                model_stats = record_model_tokens(active_model, inp_tok + out_tok)
                rem_m = model_stats.get("remaining_tokens", 0)
                all_models = get_all_models_token_status()
                m_budget = model_stats.get("budget_tokens", 100000)
                print_terminal_token_report(
                    mode="LOCAL_DATABASE_PLUS_LLM" if is_hybrid else "ONLY_LLM",
                    model_name=active_model,
                    inp_tokens=inp_tok,
                    out_tokens=out_tok,
                    total_tokens=inp_tok + out_tok,
                    query_remaining=max(0, 400 - (inp_tok + out_tok)),
                    model_budget=m_budget,
                    model_remaining=rem_m,
                )
            except Exception as e:
                rem_m = 0
                all_models = {}

            yield f"\n[TOKEN_USAGE]: {json.dumps({'input': inp_tok, 'output': out_tok, 'total': inp_tok + out_tok, 'remaining_query': max(0, 400 - (inp_tok + out_tok)), 'remaining_model': rem_m, 'model_status': all_models})}"

            USER_SESSIONS[request.user_id]["history"].append({"role": "user", "content": request.query})
            USER_SESSIONS[request.user_id]["history"].append({"role": "assistant", "content": full_text})

            target_domain = query_domains[0] if query_domains else predicted_domain
            follow_ups = generate_follow_up_questions(request.query, full_text, domain=target_domain)
            yield f"\n[FOLLOW_UPS]: {json.dumps(follow_ups)}"

            # Automatically persist stream chat turn to PostgreSQL
            try:
                stream_mode = "HYBRID" if is_hybrid else "LLM"
                calc_footer = f"Model: {active_model} | Provider: {active_provider}"
                user_prof = USER_SESSIONS.get(request.user_id, {}).get("profile")
                await log_chat_interaction(
                    session_id=request.user_id,
                    user_query=request.query,
                    bot_response=full_text,
                    execution_mode=stream_mode,
                    detected_intents=[resolved_intent] if resolved_intent else [],
                    input_tokens=inp_tok,
                    output_tokens=out_tok,
                    calculation_footer=calc_footer,
                    is_unresolved=False,
                    user_id=request.user_id,
                    user_profile=user_prof,
                )
            except Exception as stream_db_err:
                logger.warning("[DATABASE] Failed to log streaming chat turn: %s", stream_db_err)

        except asyncio.CancelledError:
            logger.info("Chat stream cancelled for user %s", request.user_id)
            raise
        except Exception as e:
            logger.error("Streaming Error in cascading router: %s", str(e), exc_info=True)
            try:
                user_prof = USER_SESSIONS.get(request.user_id, {}).get("profile")
                await log_chat_interaction(
                    session_id=request.user_id,
                    user_query=request.query,
                    bot_response="An error occurred while streaming the astrological response.",
                    execution_mode="UNRESOLVED",
                    detected_intents=[resolved_intent] if resolved_intent else [],
                    input_tokens=0,
                    output_tokens=0,
                    calculation_footer=f"Stream Exception: {str(e)}",
                    is_unresolved=True,
                    user_id=request.user_id,
                    user_profile=user_prof,
                )
            except Exception as stream_db_err:
                logger.warning("[DATABASE] Failed to log stream crash to DB: %s", stream_db_err)
            yield "\n\nAn error occurred while streaming the astrological response."

    return StreamingResponse(async_stream_generator(), media_type="text/plain; charset=utf-8")


def resolve_request_session(raw_request: Optional[Request], fallback_user_id: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """
    Resolve session ID and determine if a new/rotated cookie token needs to be set.
    Returns:
        (session_id: str, token_to_set: Optional[str])
    """
    if raw_request is not None and hasattr(raw_request, "cookies"):
        cookie_val = raw_request.cookies.get(SESSION_COOKIE_NAME)
        if cookie_val:
            is_valid, sid, needs_rotation = validate_secure_session_token(cookie_val)
            if is_valid and sid:
                if needs_rotation:
                    new_token = issue_secure_session_token(session_uuid=sid)
                    return sid, new_token
                return sid, None
        # Cookie missing or invalid: issue a new cryptographically signed session
        preferred_sid = fallback_user_id if fallback_user_id else uuid.uuid4().hex
        new_token = issue_secure_session_token(session_uuid=preferred_sid)
        _, new_sid, _ = validate_secure_session_token(new_token)
        return new_sid or preferred_sid, new_token

    # Internal test call or non-HTTP request: use fallback_user_id without setting cookie
    return (fallback_user_id if fallback_user_id else uuid.uuid4().hex), None


def _empty_query_response() -> JSONResponse:
    return JSONResponse(
        status_code=400,
        content={
            "answer": "Please provide a valid question or astrological inquiry.",
            "answer_mode": "UNSUPPORTED",
            "answer_source": "VALIDATION_ERROR",
            "intent": "empty_query",
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": [
                "What is my Moon sign?",
                "What does Saturn signify in Vedic astrology?",
                "What is a Lagna?"
            ],
            "source": "validation_guardrail",
        }
    )


async def _handle_chat(
    request: ChatRequest,
    raw_request: Optional[Request] = None,
    initial_chat_history: Optional[List[Dict[str, Any]]] = None,
    pre_resolved_session_id: Optional[str] = None,
    pre_resolved_token: Optional[str] = None,
):
    # Fast rejection of empty / whitespace-only queries
    if not request.query or not request.query.strip():
        resp = _empty_query_response()
        try:
            sid = pre_resolved_session_id or (request.user_id if request.user_id else uuid.uuid4().hex)
            await log_chat_interaction(
                session_id=sid,
                user_query=request.query or "",
                bot_response="Please provide a valid question or astrological inquiry.",
                execution_mode="UNRESOLVED",
                detected_intents=["empty_query"],
                input_tokens=0,
                output_tokens=0,
                is_unresolved=True,
                user_id=sid,
            )
        except Exception as empty_err:
            logger.warning("[DATABASE] Failed to log empty query rejection: %s", empty_err)
        return resp

    original_user_id = request.user_id

    if pre_resolved_session_id:
        session_id = pre_resolved_session_id
        token_to_set = pre_resolved_token
    else:
        session_id, token_to_set = resolve_request_session(raw_request, original_user_id)

    # Hydrate user birth profile from Neon database if request contains default or missing values
    is_default_birth = (
        getattr(request, "birth_year", 2000) == 2000
        and getattr(request, "birth_month", 1) == 1
        and getattr(request, "birth_day", 1) == 1
        and getattr(request, "birth_hour", 12.0) == 12.0
    )
    if is_default_birth:
        try:
            saved_db = await get_user_birth_details_from_db(
                user_or_session_id=original_user_id,
                session_id=session_id,
                fallback_name=getattr(request, "name", None),
            )
            if saved_db and saved_db.get("found"):
                request.birth_year = saved_db["birth_year"]
                request.birth_month = saved_db["birth_month"]
                request.birth_day = saved_db["birth_day"]
                request.birth_hour = saved_db["birth_hour"]
                request.latitude = saved_db["latitude"]
                request.longitude = saved_db["longitude"]
                request.timezone = saved_db["timezone"]
                if getattr(request, "name", None) in ("Guest", "Seeker", "", None) and saved_db.get("name"):
                    request.name = saved_db["name"]
        except Exception as db_fetch_err:
            logger.warning("[USER PROFILE] Could not fetch saved birth details from DB in _handle_chat: %s", db_fetch_err)

    # Guarantee canonical identity is bound to authenticated session_id
    request.user_id = session_id

    # ---------------------------------------------------------------------------
    # Requirement 3: Strict Profanity & Vulgarity Guardrail (Hindi / Hinglish / English)
    # ---------------------------------------------------------------------------
    abuse_decision = abuse_tracker.check_message(session_id, request.query)
    if not abuse_decision:
        is_profane, flagged_term = check_profanity_guardrail(request.query)
        if is_profane:
            state = abuse_tracker.get_session_state(session_id)
            strikes = state.get("abuse_strikes", 0) + 1
            is_term = strikes >= 3
            abuse_decision = {
                "blocked": True,
                "terminated": is_term,
                "strikes": strikes,
                "message": TERMINATED_MESSAGE if is_term else WARNING_TEMPLATE.format(count=strikes),
                "flagged_term": flagged_term
            }
            state["abuse_strikes"] = strikes
            state["last_activity"] = time.time()
            if is_term:
                state["is_terminated"] = True
                state["locked_at"] = time.time()
            with abuse_tracker._lock:
                abuse_tracker._sessions[session_id] = state

    if abuse_decision and abuse_decision.get("blocked"):
        abuse_msg = abuse_decision.get("message", TERMINATED_MESSAGE)
        is_term = abuse_decision.get("terminated", False)
        ans_mode = "TERMINATED" if is_term else "WARNING"
        ans_source = "ABUSE_LOCKOUT" if is_term else "ABUSE_WARNING"
        refusal_content = {
            "answer": abuse_msg,
            "answer_mode": ans_mode,
            "answer_source": ans_source,
            "intent": "profanity",
            "detected_intents": ["profanity"],
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": [],
            "source": "profanity_guardrail",
            "strikes": abuse_decision.get("strikes", 1),
        }
        resp = JSONResponse(status_code=200, content=refusal_content)
        if token_to_set:
            attach_session_cookie(resp, token_to_set)
        try:
            await log_chat_interaction(
                session_id=session_id,
                user_query=request.query,
                bot_response=abuse_msg,
                execution_mode="UNRESOLVED",
                detected_intents=["profanity"],
                input_tokens=0,
                output_tokens=0,
                is_unresolved=True,
                user_id=session_id,
            )
        except Exception as log_err:
            logger.warning("[DATABASE] Failed to log profanity rejection: %s", log_err)
        return resp

    # ---------------------------------------------------------------------------
    # Requirement 2: Input Sanitization & Garbage / Special Character Filtering
    # ---------------------------------------------------------------------------
    is_garbage, garbage_reason = is_garbage_or_special_char_input(request.query)
    if is_garbage:
        refusal_content = {
            "answer": GARBAGE_REFUSAL_MESSAGE,
            "answer_mode": "UNRESOLVED_INTENT",
            "answer_source": "INPUT_SANITIZER",
            "intent": "unresolved_intent",
            "detected_intents": ["unresolved_intent"],
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": [
                "What is my Moon sign?",
                "What does the 7th house signify?",
                "When will I get a job promotion?"
            ],
            "is_unresolved": True,
            "source": "sanitization_guardrail",
        }
        resp = JSONResponse(status_code=200, content=refusal_content)
        if token_to_set:
            attach_session_cookie(resp, token_to_set)
        try:
            await log_unresolved_intent(
                session_id=session_id,
                user_query=request.query,
                bot_response=GARBAGE_REFUSAL_MESSAGE,
            )
        except Exception as log_err:
            logger.warning("[DATABASE] Failed to log unresolved intent: %s", log_err)
        return resp

    # Intra-process concurrency safety: atomic history seeding
    if initial_chat_history and isinstance(initial_chat_history, list):
        async with SESSION_LOCK:
            if session_id not in USER_SESSIONS or not USER_SESSIONS[session_id].get("history"):
                sdata = USER_SESSIONS.setdefault(session_id, {
                    "turn_count": 0,
                    "history": [],
                    "profile": {"topics_asked": []}
                })
                if not sdata.get("history"):
                    valid_msgs = []
                    for m in initial_chat_history[-4:]:
                        if isinstance(m, dict) and m.get("content") and m.get("role") in ("user", "assistant"):
                            valid_msgs.append({"role": m["role"], "content": str(m["content"]).strip()})
                    if valid_msgs:
                        sdata["history"] = valid_msgs

    try:
        response = await _handle_chat_response(request, session_id=session_id)
    except asyncio.CancelledError:
        logger.info("Chat request cancelled during execution")
        raise
    except Exception as e:
        err_trace = traceback.format_exc()
        print(f"[RENDER CRITICAL ERROR] Exception during chat execution for session {session_id}: {e}\n{err_trace}", flush=True)
        logger.error(f"[RENDER CRITICAL ERROR] Exception during chat execution for session {session_id}: {e}", exc_info=True)
        
        is_hing = is_hinglish_query(request.query)
        polite_answer = (
            "Aapki kundali ka vishleshan karte samay ek takneeki samasya aayi hai. "
            "Kripya kuch kshan baad punah prayas karein, hamari team ispar karya kar rahi hai."
            if is_hing
            else "An unexpected technical issue occurred while analyzing your birth chart. "
                 "Please try again in a few moments while our system restores optimal alignment."
        )
        fallback_content = {
            "answer": polite_answer,
            "answer_mode": "CRASH_FALLBACK",
            "answer_source": "CRASH_FALLBACK",
            "intent": "system_fallback",
            "detected_intents": ["system_fallback"],
            "evidence_complete": False,
            "gemini_calls": 0,
            "evidence_ids": [],
            "related_questions": [
                "What is my Moon sign?",
                "What does my 7th house signify?",
                "When will I get a job promotion?"
            ],
            "is_unresolved": True,
            "status": "error",
        }
        response = JSONResponse(status_code=200, content=fallback_content)

    # Automatically persist JSON chat interaction to PostgreSQL
    if isinstance(response, JSONResponse):
        try:
            body_bytes = getattr(response, "body", b"")
            resp_dict = json.loads(body_bytes.decode("utf-8")) if body_bytes else {}
            bot_text = resp_dict.get("answer") or resp_dict.get("error") or "No response text."
            status_code = getattr(response, "status_code", 200)

            is_unres = (
                status_code >= 400
                or "error" in resp_dict
                or resp_dict.get("answer_mode") in ("UNSUPPORTED", "CRASH_FALLBACK", "UNRESOLVED_INTENT")
                or resp_dict.get("is_unresolved") is True
                or "Sorry, I couldn't generate a response" in str(bot_text)
                or "Please share an appropriate question" in str(bot_text)
            )

            if is_unres:
                if resp_dict.get("answer_mode") == "CRASH_FALLBACK":
                    exec_mode = "CRASH_FALLBACK"
                elif resp_dict.get("answer_mode") == "UNRESOLVED_INTENT" or "Please share an appropriate question" in str(bot_text):
                    exec_mode = "UNRESOLVED_INTENT"
                    logger.warning(
                        "\n%s\n[UNRESOLVED INTENT WARNING]\n"
                        "Session ID    : %s\n"
                        "User Query    : %s\n"
                        "Bot Response  : %s\n"
                        "Execution Mode: UNRESOLVED_INTENT\n%s",
                        "=" * 65,
                        session_id,
                        request.query,
                        bot_text,
                        "=" * 65,
                    )
                else:
                    exec_mode = "UNRESOLVED"
            else:
                raw_mode = resp_dict.get("answer_source") or resp_dict.get("answer_mode") or "LOCAL"
                raw_mode_str = str(raw_mode).upper()
                if any(k in raw_mode_str for k in ["HYBRID", "SYNTHESIS"]):
                    exec_mode = "HYBRID"
                elif any(k in raw_mode_str for k in ["LLM", "GEMINI", "GROQ"]):
                    exec_mode = "LLM"
                else:
                    exec_mode = "LOCAL"
            raw_intents = resp_dict.get("detected_intents") or resp_dict.get("intent") or []
            if isinstance(raw_intents, str):
                intents = [raw_intents]
            elif isinstance(raw_intents, list):
                intents = [str(x) for x in raw_intents]
            else:
                intents = []
            calc_footer = resp_dict.get("calculation_footer") or resp_dict.get("evidence_ids")
            if calc_footer and isinstance(calc_footer, list):
                calc_footer = f"Evidence IDs: {', '.join(str(x) for x in calc_footer)}"

            user_session_data = USER_SESSIONS.get(session_id, {})
            u_profile = dict(user_session_data.get("profile", {}))
            if getattr(request, "name", None):
                u_profile["name"] = request.name
            if getattr(request, "birth_year", None):
                u_profile["birth_year"] = request.birth_year
                u_profile["birth_month"] = getattr(request, "birth_month", 1)
                u_profile["birth_day"] = getattr(request, "birth_day", 1)
                u_profile["birth_hour"] = getattr(request, "birth_hour", 0)

            await log_chat_interaction(
                session_id=session_id,
                user_query=request.query,
                bot_response=str(bot_text),
                execution_mode=exec_mode,
                detected_intents=intents,
                input_tokens=resp_dict.get("input_tokens", 0),
                output_tokens=resp_dict.get("output_tokens", 0),
                calculation_footer=str(calc_footer) if calc_footer else None,
                is_unresolved=is_unres,
                user_id=session_id,
                user_profile=u_profile,
            )

            # Phase 4: Non-blocking dataset collection (review_status='pending', split='unassigned')
            try:
                try:
                    from backend.dataset.collector import collect_chat_example
                except ImportError:
                    from dataset.collector import collect_chat_example
                bt_known_c, hr_c = resolve_birth_time_state(request)
                chart_facts_c = {
                    "birth_time_known": bt_known_c,
                    "moon_sign_uncertain": bool(resp_dict.get("moon_sign_uncertain", False)),
                    "dasha_uncertain": bool(resp_dict.get("dasha_uncertain", False)),
                }
                if bt_known_c and resp_dict.get("house_sign"):
                    chart_facts_c["house_sign"] = resp_dict.get("house_sign")
                await collect_chat_example(
                    birth_year=int(getattr(request, "birth_year", 2000) or 2000),
                    birth_month=int(getattr(request, "birth_month", 1) or 1),
                    birth_day=int(getattr(request, "birth_day", 1) or 1),
                    birth_time_known=bt_known_c,
                    birth_hour=hr_c,
                    latitude=float(getattr(request, "latitude", 28.6139) or 28.6139),
                    longitude=float(getattr(request, "longitude", 77.2090) or 77.2090),
                    timezone_offset=float(getattr(request, "timezone", 5.5) or 5.5),
                    chart_facts=chart_facts_c,
                    user_question=request.query,
                    response_text=str(bot_text),
                    detected_domain=intents[0] if intents else None,
                    conversation_history=user_session_data.get("history", []),
                    user_id=session_id,
                    teacher_model=resp_dict.get("answer_source") or exec_mode,
                    source="live_user",
                )
            except Exception as collect_err:
                logger.warning("[DATASET COLLECTOR] Non-blocking hook failed in /chat: %s", collect_err)
        except Exception as log_err:
            err_trace = traceback.format_exc()
            print(f"[RENDER DATABASE ERROR] Failed to log JSON chat interaction: {log_err}\n{err_trace}", flush=True)
            logger.warning("[DATABASE] Failed to log JSON chat interaction: %s", log_err)

    if token_to_set:
        attach_session_cookie(response, token_to_set)

    return response


@app.post("/chat")
@limiter.limit("60/minute")
async def chat_endpoint(request: Request, chat_request: ChatRequest):
    try:
        return await _handle_chat(chat_request, raw_request=request)
    except Exception as exc:
        err_trace = traceback.format_exc()
        print(f"[RENDER CRITICAL ERROR] Unhandled exception in /chat endpoint: {exc}\n{err_trace}", flush=True)
        logger.error(f"[RENDER CRITICAL ERROR] Unhandled exception in /chat endpoint: {exc}", exc_info=True)
        
        # Neon DB Error Locking
        q_text = getattr(chat_request, "query", "") or ""
        sid = getattr(chat_request, "user_id", None) or uuid.uuid4().hex
        is_hing = is_hinglish_query(q_text)
        polite_msg = (
            "Aapki kundali ka vishleshan karte samay ek takneeki samasya aayi hai. "
            "Kripya kuch kshan baad punah prayas karein, hamari team ispar karya kar rahi hai."
            if is_hing
            else "An unexpected technical issue occurred while analyzing your birth chart. "
                 "Please try again in a few moments while our system restores optimal alignment."
        )
        try:
            await log_chat_interaction(
                session_id=sid,
                user_query=q_text,
                bot_response=polite_msg,
                execution_mode="CRASH_FALLBACK",
                is_unresolved=True,
                calculation_footer=f"Endpoint Crash: {str(exc)}",
                user_id=sid,
            )
        except Exception as db_err:
            print(f"[RENDER DATABASE ERROR] Failed to lock error in Neon DB: {db_err}", flush=True)
            logger.error("[RENDER DATABASE ERROR] Failed to lock error in Neon DB: %s", db_err, exc_info=True)

        return JSONResponse(
            status_code=200,
            content={
                "answer": polite_msg,
                "answer_mode": "CRASH_FALLBACK",
                "answer_source": "CRASH_FALLBACK",
                "intent": "system_fallback",
                "detected_intents": ["system_fallback"],
                "evidence_complete": False,
                "gemini_calls": 0,
                "evidence_ids": [],
                "related_questions": [
                    "What is my Moon sign?",
                    "What does my 7th house signify?",
                    "When will I get a job promotion?"
                ],
                "is_unresolved": True,
                "status": "error",
            }
        )


def _safe_int(val: Any, default: Any, min_val: int, max_val: int) -> Any:
    try:
        v = int(val)
        return v if min_val <= v <= max_val else default
    except (ValueError, TypeError):
        return default


def _safe_finite_float(val: Any, default: float, min_val: float, max_val: float) -> float:
    try:
        v = float(val)
        if not math.isfinite(v):
            return default
        return v if min_val <= v <= max_val else default
    except (ValueError, TypeError):
        return default


def _safe_calendar_date(
    year_val: Any,
    month_val: Any,
    day_val: Any,
    default: Tuple[int, int, int] = (2000, 1, 1),
) -> Tuple[int, int, int]:
    try:
        y = int(year_val)
        m = int(month_val)
        d = int(day_val)
        if not (1900 <= y <= 2100):
            return default
        valid_date = datetime.date(y, m, d)
        return valid_date.year, valid_date.month, valid_date.day
    except (ValueError, TypeError, OverflowError):
        return default


@app.post("/api/chat")
@limiter.limit("60/minute")
async def api_chat_endpoint(request: Request, api_req: ApiChatRequest):
    """
    Thin compatibility adapter for /api/chat:
    Translates ApiChatRequest into canonical ChatRequest and delegates directly
    to the unified _handle_chat pipeline.
    Guarantees:
    - Immediate 400 rejection for whitespace-only or empty prompts.
    - Derives identity strictly from validated HMAC session (single resolution, zero 'default_user' fallback).
    - Strict calendar date validation (rejects invalid dates like Feb 31) and finite numeric clamping (rejects NaN/inf).
    - Explicit birth authority rule: stored birth profile is authoritative when explicit birth fields are omitted;
      validated updates permitted when explicit birth fields are provided (clears history on update to prevent cross-profile bleeding).
    - Records already_greeted in session profile.
    - Prevents client history injection into existing sessions via concurrency-safe lock.
    - Server-verified chart computation (ephemeris/FreeAstrologyAPI authority).
    - Attaches HMAC session cookie to all response paths (JSON and Streaming).
    - Robust exception catching with Render console logging and Neon DB error locking.
    """
    try:
        clean_prompt = (api_req.prompt or "").strip()
        if not clean_prompt:
            return _empty_query_response()

        profile = api_req.user_profile or {}
        profile_user_id = profile.get("user_id") or profile.get("id") or profile.get("email")

        # Step 1: Authoritative session resolution preserving client profile identifier
        session_id, token_to_set = resolve_request_session(request, fallback_user_id=profile_user_id)

        # Step 2: Concurrency-safe profile & birth authority lookup
        async with SESSION_LOCK:
            existing_session = USER_SESSIONS.setdefault(session_id, {
                "turn_count": 0,
                "history": [],
                "profile": {"topics_asked": []}
            })
            existing_birth = existing_session.get("birth_key")

            # Explicitly track already_greeted in session profile
            existing_session.setdefault("profile", {})["already_greeted"] = bool(
                api_req.already_greeted or existing_session.get("turn_count", 0) > 0
            )

        # Sanitize demographic fields
        name_clean = str(profile.get("name") or "Guest")[:50].strip() or "Guest"

        # Step 3: Birth profile authority rule
        # Stored birth profile is authoritative unless client explicitly supplies birth parameters for an update
        has_explicit_birth = any(
            k in profile for k in ("birth_year", "birth_month", "birth_day", "birth_hour", "latitude", "longitude")
        )
        if existing_birth and not has_explicit_birth:
            # Preserves existing verified session birth details across follow-up turns
            by, bm, bd, bh, bmin, bsec, lat, lon, tz = existing_birth
            b_hour_float = bh + (bmin / 60.0) + (bsec / 3600.0)
        else:
            # Validated updates: strict calendar date and finite float validation
            by, bm, bd = _safe_calendar_date(
                profile.get("birth_year", 2000),
                profile.get("birth_month", 1),
                profile.get("birth_day", 1),
                default=(2000, 1, 1),
            )
            b_hour_float = _safe_finite_float(profile.get("birth_hour"), 12.0, 0.0, 23.9999)
            lat = _safe_finite_float(profile.get("latitude"), 20.5937, -90.0, 90.0)
            lon = _safe_finite_float(profile.get("longitude"), 78.9629, -180.0, 180.0)
            tz = _safe_finite_float(profile.get("timezone"), 5.5, -12.0, 14.0)

            # If client omitted explicit birth fields, fetch saved birth details from Neon DB
            if not has_explicit_birth:
                try:
                    saved_db = await get_user_birth_details_from_db(
                        user_or_session_id=profile_user_id,
                        session_id=session_id,
                        fallback_name=profile.get("name"),
                    )
                    if saved_db and saved_db.get("found"):
                        by = saved_db["birth_year"]
                        bm = saved_db["birth_month"]
                        bd = saved_db["birth_day"]
                        b_hour_float = saved_db["birth_hour"]
                        lat = saved_db["latitude"]
                        lon = saved_db["longitude"]
                        tz = saved_db["timezone"]
                        if name_clean in ("Guest", "Seeker", "", None) and saved_db.get("name"):
                            name_clean = saved_db["name"]
                except Exception as db_err:
                    logger.warning("[USER PROFILE] api_chat_endpoint DB fetch error: %s", db_err)
        age_clean = _safe_int(profile.get("age"), None, 1, 120) if profile.get("age") is not None else None
        gender_clean = str(profile.get("gender") or "")[:20].strip() or None
        life_stage_clean = str(profile.get("life_stage") or "")[:30].strip() or None
        rel_status_clean = str(profile.get("relationship_status") or "")[:30].strip() or None

        canonical_request = ChatRequest(
            user_id=session_id,  # Explicitly bound to authoritative session
            query=clean_prompt,
            name=name_clean,
            age=age_clean,
            gender=gender_clean,
            life_stage=life_stage_clean,
            relationship_status=rel_status_clean,
            birth_year=by,
            birth_month=bm,
            birth_day=bd,
            birth_hour=b_hour_float,
            latitude=lat,
            longitude=lon,
            timezone=tz,
        )

        return await _handle_chat(
            canonical_request,
            raw_request=request,
            initial_chat_history=api_req.chat_history,
            pre_resolved_session_id=session_id,
            pre_resolved_token=token_to_set,
        )
    except Exception as exc:
        err_trace = traceback.format_exc()
        print(f"[RENDER CRITICAL ERROR] Unhandled exception in /api/chat endpoint: {exc}\n{err_trace}", flush=True)
        logger.error(f"[RENDER CRITICAL ERROR] Unhandled exception in /api/chat endpoint: {exc}", exc_info=True)
        
        q_text = getattr(api_req, "prompt", "") or ""
        sid = uuid.uuid4().hex
        try:
            resolved_sid, _ = resolve_request_session(request)
            if resolved_sid:
                sid = resolved_sid
        except Exception:
            pass

        is_hing = is_hinglish_query(q_text)
        polite_msg = (
            "Aapki kundali ka vishleshan karte samay ek takneeki samasya aayi hai. "
            "Kripya kuch kshan baad punah prayas karein, hamari team ispar karya kar rahi hai."
            if is_hing
            else "An unexpected technical issue occurred while analyzing your birth chart. "
                 "Please try again in a few moments while our system restores optimal alignment."
        )
        try:
            await log_chat_interaction(
                session_id=sid,
                user_query=q_text,
                bot_response=polite_msg,
                execution_mode="CRASH_FALLBACK",
                is_unresolved=True,
                calculation_footer=f"ApiChat Crash: {str(exc)}",
                user_id=sid,
            )
        except Exception as db_err:
            print(f"[RENDER DATABASE ERROR] Failed to lock error in Neon DB: {db_err}", flush=True)

        return JSONResponse(
            status_code=200,
            content={
                "answer": polite_msg,
                "answer_mode": "CRASH_FALLBACK",
                "answer_source": "CRASH_FALLBACK",
                "intent": "system_fallback",
                "detected_intents": ["system_fallback"],
                "evidence_complete": False,
                "gemini_calls": 0,
                "evidence_ids": [],
                "related_questions": [
                    "What is my Moon sign?",
                    "What does my 7th house signify?",
                    "When will I get a job promotion?"
                ],
                "is_unresolved": True,
                "status": "error",
            }
        )


@app.get("/api/tokens")
@app.get("/api/model-tokens")
async def get_token_status_endpoint():
    """Returns the live token usage and remaining tokens for each LLM model."""
    try:
        from backend.answer_synthesizer import get_all_models_token_status
    except ImportError:
        from answer_synthesizer import get_all_models_token_status
    return JSONResponse(content={
        "status": "success",
        "models": get_all_models_token_status()
    })


@app.get("/admin/unresolved-queries")
async def get_admin_unresolved_queries(
    limit: int = 50,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
):
    """
    Admin endpoint to query and review questions the chatbot failed to answer (is_unresolved == True).
    Allows monitoring, tracking token metrics, and auditing chatbot accuracy.
    """
    records, total_count = await get_unresolved_queries(db, limit=limit, offset=offset)
    return JSONResponse(
        content={
            "status": "success",
            "total_unresolved": total_count,
            "limit": limit,
            "offset": offset,
            "unresolved_queries": [record.to_dict() for record in records],
        }
    )


@app.post("/admin/resolve-query/{message_id}")
async def resolve_admin_query(
    message_id: str,
    db: AsyncSession = Depends(get_db),
):
    """
    Admin endpoint to mark an unresolved query as resolved after retraining, rule addition, or review.
    """
    record = await mark_query_resolved(db, message_id=message_id)
    if not record:
        raise HTTPException(status_code=404, detail="Unresolved query record not found.")
    return JSONResponse(
        content={
            "status": "success",
            "message": "Query marked as resolved.",
            "record": record.to_dict(),
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)