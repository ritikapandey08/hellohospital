# HelloHospital v2 — Secure AI Care Continuity

Converts clinical summaries into empathetic WhatsApp messages with full PII protection.

---

## 3-Minute Demo Video
watch (unlisted): https://youtu.be/XGF47hDr89o

## PPT
view- https://docs.google.com/presentation/d/186GyU4E1ftjmoGJY3DDK7X_E9m3SbcED/edit?usp=sharing&ouid=109254946157696242849&rtpof=true&sd=true

## File Structure

```
hellohospital_v2/
├── main.py            ← FastAPI backend (run this)
├── auth.py            ← JWT login / token verification
├── pii_masker.py      ← PII masking engine (regex + spaCy NER)
├── prompts.py         ← Structured CoT + role persona prompt
├── index.html         ← Full frontend UI (served at localhost:8000/)
├── .env               ← Your secrets (YOU create this — never commit)
├── .env.example       ← Template showing what goes in .env
├── .gitignore         ← Keeps .env out of GitHub
└── requirements.txt   ← Python packages
```

---

## Setup (Step by Step)

### Step 1 — Create your .env file
Copy `.env.example` → rename to `.env` → fill in values:

```
GROQ_API_KEY=your_key_from_console.groq.com

# Generate this yourself (run once in terminal):
# python3 -c "import secrets; print(secrets.token_hex(32))"
JWT_SECRET_KEY=paste_64_char_random_string_here

JWT_ALGORITHM=HS256
JWT_EXPIRE_MINUTES=60

DEMO_USERNAME=hellohospital
DEMO_PASSWORD=Care@2025

APP_ENV=development
ALLOWED_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
```

### Step 2 — Install Python packages
```bash
pip3 install -r requirements.txt --user
```

### Step 3 — Download spaCy NER model (free, one-time)
```bash
python3 -m spacy download en_core_web_sm
```
If this fails, the app still works — it falls back to regex-only PII detection.

### Step 4 — Start the server
```bash
python3 -m uvicorn main:app --reload
```

### Step 5 — Open in browser
Go to: **http://localhost:8000**

Login with:
- Username: `hellohospital` (or whatever you set in .env)
- Password: `Care@2025` (or whatever you set in .env)

---

## Security Architecture

### 1. JWT Authentication
- Every protected endpoint requires a valid JWT bearer token
- Tokens expire after 60 minutes (configurable in .env)
- Passwords are stored as bcrypt hashes — never plain text
- 401 returned instantly if token is missing, expired, or tampered

### 2. PII Masking Pipeline
```
Raw clinical text
      ↓
Regex patterns (phone, email, Aadhaar, DOB, patient ID...)
      ↓
spaCy NER (person names, locations, organisations...)
      ↓
Masked text (e.g. "Rahul Sharma" → "[NER_PERSON_1]")
      ↓
Groq LLM sees ONLY tokenised text — never raw PII
      ↓
LLM response has tokens restored → final message
      ↓
Patient receives correct, personalised WhatsApp message
```

### 3. Data Handling
- No patient data is stored anywhere
- PDF text is extracted in memory — nothing written to disk
- PII restoration mapping (`store`) lives only in RAM for the duration of one request

---

## .gitignore (create this file)
```
.env
__pycache__/
*.pyc
.DS_Store
```

---

## Prompting Technique
**Structured Chain-of-Thought + Role Persona**
Reference: Wei et al. (2022) — "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" — NeurIPS 2022

The model is assigned a persona ("Dr. Meera") and forced to internally reason through 5 steps (patient, medicines, lifestyle, follow-up, tone audit) before producing the final output. The reasoning is hidden — only the WhatsApp message is returned.

---

## Scaling to 10,000+ Summaries/Day
1. Celery + Redis — async job queues, process in background
2. Groq Batch API — batch multiple summaries per API call
3. Nginx + Docker — horizontal scaling with load balancer
4. Redis caching — cache responses for common diagnoses
5. WhatsApp Business API — direct sending, no copy-paste
