# CivicAssist

**CivicAssist helps residents report local problems, understand how they can be resolved, and follow the response from report to closure.** It gives municipal administrators a clearer way to review complaints and lets residents help with safe, community-solvable fixes.

## Key features

- **Simple issue reporting:** Residents submit a description, location, and photo through the citizen portal.
- **Clear complaint handling:** Reports are grouped by issue, categorized, prioritized, and routed into a step-by-step workflow.
- **Guideline-based recommendations:** The admin dashboard shows relevant instructions from the municipal reference PDFs, with source citations for review.
- **Visible progress:** Administrators inspect the issue, assign a team, record the work, and ask the reporting resident to confirm the result.
- **Community Fix Board:** Administrators can publish suitable low-risk tasks with instructions. Residents upload photo proof; each verified fix earns 10 credits.
- **One sign-in for two roles:** Citizens can register, while administrator accounts are created by an administrator.
- **Image review support:** An optional CNN can flag suspicious images and, when trained on suitable civic examples, estimate issue severity. It does not make the final decision or award credits.

## 1. The problem

Many civic complaints still move through paper forms, in-person visits, and referrals between municipal departments. Residents may have to follow up repeatedly, and it can be difficult to know who is handling an issue, what should happen next, or whether the work is complete.

Residents also need a clearer view of the problems in their area. Some issues need trained municipal staff; others may be safe for community members to help resolve when given practical instructions. Without that distinction, people may not know how to contribute or how their work will be recognized.

CivicAssist brings reporting, guidance, assignment, progress updates, and citizen confirmation into one portal. It is designed to make the process easier to follow for residents and easier to coordinate for administrators.

## 2. How complaint handling works

### Resident report

The resident enters the issue description and location, then may attach a photo. CivicAssist analyzes the text and places the report in a supported issue area. Similar reports about the same place can be grouped so administrators can see how many residents reported the issue without treating each report as a separate repair task.

### Admin review and resolution

The admin dashboard presents the category, priority, grouped report count, evidence, and recommended next steps. The backend searches the reference PDFs for relevant guidance and prepares a concise resolution plan, department, target timeline, and escalation path. The administrator reviews that recommendation and remains responsible for the decision.

The normal municipal workflow is:

```mermaid
flowchart LR
    A[Resident reports issue] --> B[Categorize and prioritize]
    B --> C[Group matching reports]
    C --> D[Retrieve relevant PDF guidance]
    D --> E[Admin reviews and inspects]
    E --> F[Assign municipal team]
    F --> G[Record completed work]
    G --> H[Resident confirms resolution]
    H -->|Resolved| I[Close complaint]
    H -->|Not resolved| E
    E -->|Safe and suitable task| J[Publish on Community Fix Board]
    J --> K[Resident completes task and uploads photo]
    K --> L[Admin verifies proof and awards credits]
```

Administrators can mark suitable, low-risk work for the **Community Fix Board** and provide clear instructions. A resident can complete the task and submit photo proof. Credits are awarded only after an administrator verifies the proof. Tasks that need professional equipment, authority, or safety controls should stay with the responsible municipal team.

### Guidelines used for the six focus areas

| Focus area | Reference used by the guidance search |
|---|---|
| Roads, traffic, and pedestrian facilities | [IRC:103 pedestrian facilities reference](<Guidelines for Pedestrian Facilities.pdf>) |
| Water supply and urban drainage | [AMRUT 2.0 guidelines](<AMRUT_2.0_Operational_Guidelines.pdf>); [Storm Water Drainage Systems manual](<Manual on Storm Water Drainage Systems.pdf>) |
| Solid waste and sanitation | [Swachh Bharat Mission – Urban 2.0](<swachh-bharat-2.pdf>); [Solid Waste Management Guidebook](<Solid Waste Management Guidebook.pdf>) |
| Air pollution and environmental control | [National Clean Air Programme (NCAP) guidelines](<OM_and_Funding_Guidelines.pdf>) |
| Public health and stray animal management | [Animal Birth Control Rules, 2023 reference](<Animal Management.pdf>) |
| Urban planning and building governance | [Model Building Bye-Laws (MBBL), 2016 reference](<Building Governance.pdf>) |

Reports outside these focus areas can receive general AI assistance in the citizen portal. The PDF-based workflow is intended for the six areas above.

## 3. Technologies and what they do

| Technology | How it is used in CivicAssist |
|---|---|
| HTML, CSS, JavaScript | The citizen portal, admin dashboard, complaint forms, and workflow screens. |
| Python and FastAPI | The application server, sign-in, complaint APIs, permissions, and workflow actions. |
| SQLite | Stores accounts, complaints, grouped reports, workflow history, and community-fix submissions locally. |
| LangChain | Loads the municipal PDFs, splits them into searchable sections, retrieves relevant guidance, and builds recommendations. |
| Sentence Transformers | Finds text with similar meaning, such as related complaints and guideline passages. |
| FAISS | Searches those text vectors efficiently and supports similar-complaint grouping. |
| Natural language processing (Ollama and fallback rules) | Understands issue descriptions, assigns a focus area, and gives general guidance for out-of-scope requests. A local language model is optional. |
| PyTorch and Pillow | The optional CNN image-review pipeline and image preparation. |
| Hugging Face Datasets | Can fetch CIFAKE for an authenticity-model experiment. Severity training needs civic photos with severity labels. |
| Pydantic | Checks incoming form and API data before the application uses it. |

## 4. Demo

**A public live demo is not hosted yet.** The interactive app needs its Python backend and local data store; the PDF and language-model features also need their local resources. GitHub can display this README and the project files, but it cannot run the backend directly from the repository page.

To see the working interface, follow the local run steps below. GitHub renders the workflow diagram above as a quick visual overview. The interface source is in [`frontend/`](frontend/).

## 5. Run it locally

From PowerShell, in the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create the first administrator account:

```powershell
python scripts\create_admin.py
```

The command asks for the admin name, email, and password. Citizens can register from the sign-in page. Both roles use the same sign-in form.

Start the app:

```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). Ollama is optional for local model-assisted analysis; when it is unavailable, the app uses its configured fallback behavior.

## 6. Image review and model limits

The CNN has separate image-authenticity and issue-severity outputs. CIFAKE can be used for an authenticity experiment; it does not contain civic issue severity labels. Its results are advisory: image scores do not close complaints, replace administrator review, or grant community credits. Accuracy and class metrics are reported from a held-out test split after training; no accuracy is claimed when there is no trained model and suitable test data.

For the training workflow, dataset labels, and PowerShell commands, see [`docs/CNN_IMAGE_REVIEW.md`](docs/CNN_IMAGE_REVIEW.md). A starter dataset can be fetched by the training code, but a reliable civic model would require diverse, locally relevant photos labeled for authenticity and issue severity.

## 7. Data and account security

Passwords are stored as salted PBKDF2 hashes rather than plain text. Sign-in uses revocable server-side sessions, and admin-only actions are checked by the backend. Local complaint records, uploaded photos, model weights, and dataset caches are kept under `data/` and excluded from Git.

## Project structure

| Folder or file | Purpose |
|---|---|
| [`frontend/`](frontend/) | Citizen and administrator interface. |
| [`app/main.py`](app/main.py) | FastAPI application and API access rules. |
| [`app/langchain_pdf.py`](app/langchain_pdf.py) | PDF retrieval and guideline-based workflow recommendations. |
| [`app/vision.py`](app/vision.py) | Optional CNN training and image review. |
| [`app/database.py`](app/database.py) and [`app/auth.py`](app/auth.py) | Complaint records, accounts, and sessions. |
| [`scripts/create_admin.py`](scripts/create_admin.py) | Local administrator account setup. |
| [`docs/CNN_IMAGE_REVIEW.md`](docs/CNN_IMAGE_REVIEW.md) | CNN data and training guide. |

## Sample complaint import

To import a JSON dataset into the local database, run:

```powershell
python scripts\import_complaints_json.py "C:\path\to\complaints.json"
```
