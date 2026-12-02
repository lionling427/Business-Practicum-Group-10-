# EngagAI application guide

EngagAI combines Q12 survey analysis, available outcome data, and optional GW Azure OpenAI explanations in a Streamlit app. Calculations, flags, rankings, and financial estimates come from application code. AI wording does not create or validate those underlying results. The bundled demonstration data is synthetic.

## Contents

- [Setup and launch](#setup-and-launch)
- [Prototype sign-in accounts](#prototype-sign-in-accounts)
- [Upload data and demo flow](#upload-data-and-demo-flow)
- [Roles and navigation](#roles-and-navigation)
- [How results and AI fit together](#how-results-and-ai-fit-together)
- [GW Azure OpenAI integration](#gw-azure-openai-integration)
- [Privacy and limitations](#privacy-and-limitations)
- [Offline tests](#offline-tests)

## Setup and launch

From this directory, with Python available:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Sign in with an account below, then upload the demo CSV. Uploads are session-local and must be repeated after a new sign-in.

## Prototype sign-in accounts

These credentials are defined in [`src/auth.py`](src/auth.py) for the local demonstration only. They are public prototype passwords, not production credentials or Azure API credentials.

| Role | User ID | Password |
| --- | --- | --- |
| CEO/CFO | `executive` | `EngagAI-Exec-2026` |
| HR | `hr` | `EngagAI-HR-2026` |
| Manager | `M000004` | `EngagAI-M000004` |
| Manager | `M000013` | `EngagAI-M000013` |
| Manager | `M000015` | `EngagAI-M000015` |

## Upload data and demo flow

The uploader in [`app.py`](app.py) accepts CSV or `.xlsx`. Core survey fields are `employee_id` and `Q01`–`Q12` on the 1–5 scale. `department` and `team_id` enable group views; `manager_id` is needed to authorize Manager accounts. A `wave` or survey date supports time comparisons. The ingestion module defines supported optional fields, including `responded` and observed turnover, absence, and performance columns. Missing outcomes can leave outcome-dependent findings unavailable even when Q12 views render. A reported team or team/wave item needs at least five respondents.

For the reviewer demo, run the app, sign in, and click **Survey data** in the sidebar. In the file picker, navigate to the repository's `synthetic_data_v2` folder and select [`gallup_5yr_demo_upload.csv`](../synthetic_data_v2/gallup_5yr_demo_upload.csv). This is one upload containing the five-year demonstration dataset. Use the same file when signing in as another role. Manager accounts see only their authorized team data from that upload.

## Roles and navigation

| Role | Analysis context | Main experience |
| --- | --- | --- |
| CEO/CFO | Full uploaded data | Executive summary, Strategy, Financial impact, Predictions & risk, Team drill-down, Trust, Tools |
| HR | Full uploaded data | The same main pages, including authorized selected-team evidence and Ask AI handoff |
| Manager | Teams assigned to the signed-in `manager_id` in the latest wave; an authorized team can be selected | Overview, Act, Predictions, Trust, Tools; Financial impact and Team drill-down are not in Manager navigation |

All roles use the uploader. The login is a prototype credential system, not production identity management. Manager access is scoped before Manager-facing analysis; changing upload, identity, or scope invalidates relevant session context.

## How results and AI fit together

Existing analytics compute Q12 summaries, team views, predictions, observed outcome relationships, and financial scenarios where inputs and quality gates permit. Page charts and the analyst result catalog expose those application results. Ask AI can retrieve authorized results, answer follow-ups, and create supported chart/deck artifacts; Manager Coach can turn a verified team brief and project-curated practice basis into a coaching note. Suggestions are proposals for human review, not proven effects or guaranteed savings.

```mermaid
flowchart LR
    A[Sign in and upload] --> B[Normalize and validate]
    B --> C[Role-authorized data]
    C --> D[Existing analytics and team brief]
    D --> E[Pages, charts, and result catalog]
    D --> F[Manager Coach basis]
    E --> G[Ask AI evidence]
    F --> H[Manager Coach]
    G --> I[Shared GW Azure OpenAI client]
    H --> I
    I --> J[Response checks and safe fallback]
    J --> K[Displayed explanation or coaching note]
```

The app checks generated answers against available numbers, claims, sources, and authorization rules. An accepted Ask AI response is marked **“AI-generated explanation from verified results”** and shows a **“Based on”** evidence section. A deterministic fallback or unavailable message can appear when a provider call fails or a response cannot be verified. A visible coaching note alone does not prove that an LLM call succeeded.

## GW Azure OpenAI integration

The integration uses the `openai` Python package's `AzureOpenAI` client. [`src/agent.py`](src/agent.py) loads `KEY=VALUE` lines from this application's `.env` without overriding process environment variables, then creates the shared client. The supported configuration names are:

| Name | Purpose |
| --- | --- |
| `GW_AZURE_OPENAI_KEY` | Required API key for a provider call |
| `GW_AZURE_OPENAI_RESOURCE` | Azure resource name; code has a default, but set this explicitly for the intended GW resource |
| `GW_AZURE_OPENAI_DEPLOYMENT` | Deployment name; code has a default, but set this explicitly for the intended deployment |

Copy [`.env.example`](.env.example) to a local `.env` and replace placeholders with values provided through an approved channel, or set the same variables in the server process environment. `.env` is ignored by [`.gitignore`](.gitignore). Never commit a real key or paste it into a README. Resource and deployment are read when the module loads, so restart the app after changing them. The code constructs the Azure endpoint from the resource name and uses API version `2024-12-01-preview`; it does not require a separate endpoint variable.

The main call paths are [`src/tools/analyst_runtime.py`](src/tools/analyst_runtime.py) for general Ask AI, [`src/tools/team_followups.py`](src/tools/team_followups.py) for selected-team follow-ups, and [`src/tools/manager_coach.py`](src/tools/manager_coach.py) for the coaching note. They use the shared client and Azure chat completions. The client has a finite 30-second request timeout and disables SDK retries (`max_retries=0`); application call paths impose their own bounded attempts or corrective verification retry. Generated text is checked before display, and failed output is withheld in favor of a safe message or verified deterministic fallback. Some supported requests may still be unavailable because the upload lacks required evidence or a quality gate fails.

**Integration evidence:** these code paths and mocked offline tests show how EngagAI connects to GW Azure OpenAI. They do not establish that a live request succeeded in a reviewer environment. No live integration check is included in this documentation package.

## Privacy and limitations

- Manager data is limited to authorized teams, and selected-team material is rebuilt under current authorization. Group reporting uses a five-respondent minimum; individual employee scores and individual risk are not intended for display.
- Observed survey differences, modeled risk, and financial opportunities are different evidence types. Associations do not prove causation; modeled opportunities are not measured profit or guaranteed savings.
- Waves used for a current survey view, an observed outcome, or a validated model can differ. Read each result's wave and availability note before comparing them.
- The current authentication is for demonstration. Uploads and conversation state are session-bound. AI verification reduces unsupported output but cannot prove every qualitative recommendation.

## Offline tests

From this directory, after installing requirements:

```powershell
python -m pytest -q -p no:cacheprovider tests/test_auth.py tests/test_genai_reliability.py tests/test_analyst_workbench.py tests/test_manager_coach.py tests/test_manager_views.py
```

These are focused authentication, Ask AI, and Manager checks using test doubles for provider calls; normal test runs do not require live Azure credentials. Additional tests live in [`tests/`](tests/). Test passage is evidence for local behavior, not proof of live GW connectivity.
