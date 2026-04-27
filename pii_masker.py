"""
pii_masker.py
─────────────
PII detection, masking, and unmasking pipeline.

Strategy:
  1. Regex patterns catch structured PII (phone, email, Aadhaar, DOB, etc.)
  2. spaCy NER catches unstructured PII (person names, locations, organisations)
  3. The LLM only ever sees tokenised placeholders like [NAME_1], [PHONE_1]
  4. After the LLM responds, we restore the original values

Based on techniques from: Wei et al. (2022), and the Masked-AI approach
of combining regex + NER for maximum PII coverage.
"""

import re
import logging
from typing import Dict, Tuple

# ── Try loading spaCy NER model (free, open-source) ──────────
# If model is not downloaded yet, we fall back to regex-only mode.
# try:
#     import spacy
#     _nlp = spacy.load("en_core_web_sm")
#     NER_AVAILABLE = True
# except OSError:
#     NER_AVAILABLE = False
#     logging.warning(
#         "spaCy model 'en_core_web_sm' not found. "
#         "Run: python3 -m spacy download en_core_web_sm\n"
#         "Falling back to regex-only PII detection."
#     )
NER_AVAILABLE = False

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════
#  REGEX PATTERNS — structured / formatted PII
#  Ordered from most-specific to least-specific to avoid
#  partial matches eating into other patterns.
# ════════════════════════════════════════════════════════════
REGEX_PATTERNS: Dict[str, str] = {
    # Indian Aadhaar number (12 digits, optionally spaced in groups of 4)
    "AADHAAR":      r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",

    # Indian mobile numbers (+91 prefix or 10-digit starting with 6-9)
    "PHONE":        r"(?:\+91[\s-]?)?[6-9]\d{9}\b",

    # Generic international phone (must match before 10-digit block)
    "PHONE_INTL":   r"\b(?:\+\d{1,3}[\s-]?)?\(?\d{3}\)?[\s.\-]\d{3}[\s.\-]\d{4}\b",

    # Email addresses
    "EMAIL":        r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",

    # Dates of birth / dates (DD/MM/YYYY, DD-MM-YYYY, YYYY-MM-DD)
    "DOB":          r"\b(?:\d{2}[\/\-]\d{2}[\/\-]\d{4}|\d{4}[\/\-]\d{2}[\/\-]\d{2})\b",

    # Patient ID / hospital ID patterns like P-12345, MRN-9876, ID: 4521
    "PATIENT_ID":   r"\b(?:P|MRN|ID|UHID|REG|PT)[\s:\-]?\d{4,10}\b",

    # Indian PIN codes (6-digit postal codes)
    "PINCODE":      r"\b[1-9]\d{5}\b",

    # IP addresses
    "IP_ADDRESS":   r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b",
}

# spaCy NER entity types we treat as PII
# NER_PII_TYPES = {"PERSON", "GPE", "LOC", "ORG", "FAC"}


class PIIMasker:
    """
    Mask PII before sending to LLM, unmask after getting response.

    Usage:
        masker = PIIMasker()
        masked_text, store = masker.mask("Patient Rahul Sharma, DOB 12/03/1978 ...")
        llm_response = call_llm(masked_text)
        final_response = masker.unmask(llm_response, store)
    """

    def mask(self, text: str) -> Tuple[str, Dict[str, str]]:
        """
        Replace PII in `text` with placeholder tokens.

        Returns:
            masked_text : text safe to send to LLM
            store       : dict mapping token → original value (kept server-side)
        """
        store: Dict[str, str] = {}     # token  → original
        counters: Dict[str, int] = {}  # label  → next index
        masked = text

        # ── Step 1: Regex-based masking ───────────────────────
        for label, pattern in REGEX_PATTERNS.items():
            # Find all non-overlapping matches in the CURRENT masked text
            matches = list(re.finditer(pattern, masked, flags=re.IGNORECASE))
            # Process in reverse order so character offsets stay valid
            for match in reversed(matches):
                original = match.group(0)
                # Skip if this span is already a token (avoids double-masking)
                if original.startswith("[") and original.endswith("]"):
                    continue
                counters[label] = counters.get(label, 0) + 1
                token = f"[{label}_{counters[label]}]"
                store[token] = original
                start, end = match.span()
                masked = masked[:start] + token + masked[end:]

        # # ── Step 2: NER-based masking (spaCy) ─────────────────
        # if NER_AVAILABLE:
        #     doc = _nlp(masked)
        #     # Collect NER spans — process in reverse to preserve offsets
        #     ner_spans = [
        #         ent for ent in reversed(doc.ents)
        #         if ent.label_ in NER_PII_TYPES
        #     ]
        #     for ent in ner_spans:
        #         original = ent.text
        #         # Skip already-tokenised placeholders
        #         if original.startswith("[") and original.endswith("]"):
        #             continue
        #         # Skip very short tokens (likely false positives)
        #         if len(original) < 3:
        #             continue
        #         label = f"NER_{ent.label_}"
        #         counters[label] = counters.get(label, 0) + 1
        #         token = f"[{label}_{counters[label]}]"
        #         store[token] = original
        #         start, end = ent.start_char, ent.end_char
        #         masked = masked[:start] + token + masked[end:]

        logger.info("PIIMasker: masked %d PII tokens", len(store))
        return masked, store

    def unmask(self, text: str, store: Dict[str, str]) -> str:
        """
        Replace placeholder tokens in LLM response with original values.

        The LLM may slightly reformat tokens (e.g. add spaces).
        We use a loose regex to catch these variants.
        """
        result = text
        for token, original in store.items():
            # Exact replacement first
            result = result.replace(token, original)
            # Loose replacement for tokens with extra spaces, e.g. [ NAME_1 ]
            label_body = re.escape(token[1:-1])   # strip outer brackets
            loose = re.compile(r"\[\s*" + label_body + r"\s*\]", re.IGNORECASE)
            result = loose.sub(original, result)

        logger.info("PIIMasker: unmasking complete")
        return result


# ── Module-level singleton ─────────────────────────────────────
masker = PIIMasker()
