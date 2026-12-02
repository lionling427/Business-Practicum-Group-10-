# EngagAI

EngagAI is a Streamlit decision-support application for exploring employee engagement survey results alongside available business outcomes. It presents verified calculations in role-appropriate views and can use GW Azure OpenAI to explain those results. The synthetic demonstration data is for product review, not evidence about a real employer.

## Contents

- [Run the application](#run-the-application)
- [Repository map](#repository-map)
- [Reviewer route](#reviewer-route)
- [GW Azure OpenAI connection](#gw-azure-openai-connection)

## Run the application

From the repository root, with Python available:

```powershell
cd gallup-engagement-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Sign in with a prototype account listed in the [app README](gallup-engagement-agent/README.md#prototype-sign-in-accounts). Once the app is running, click **Survey data** in the sidebar, browse to `synthetic_data_v2`, and upload [`gallup_5yr_demo_upload.csv`](synthetic_data_v2/gallup_5yr_demo_upload.csv). Repeat the upload after each new sign-in. The app README at `gallup-engagement-agent/README.md` is the detailed application guide; there is no separate guide file.

## Repository map

| Location | Purpose |
| --- | --- |
| [Application](gallup-engagement-agent/) | Streamlit entry point, pages, analytics, AI integration, and tests |
| [App README / application guide](gallup-engagement-agent/README.md) | Setup, accounts, architecture, privacy, GW integration, and limitations |
| [Five-year demo upload](synthetic_data_v2/gallup_5yr_demo_upload.csv) | Single CSV to upload for the reviewer demo |
| [Change log](CHANGES_v4.md) | Project changes and implementation history |

## Reviewer route

1. Read the [app README](gallup-engagement-agent/README.md) for accounts, the role map, and the separation between calculations and AI wording.
2. After launching the app, sign in and click **Survey data**. In the file picker, go to `synthetic_data_v2` and select `gallup_5yr_demo_upload.csv`.
3. Review Executive summary, Strategy, Financial impact, Predictions & risk, Team drill-down, Trust, and Tools under an authorized CEO/CFO or HR account. Review the team-scoped Overview, Act, Predictions, Trust, and Tools under a Manager account.
4. Review the [GW Azure OpenAI integration section](gallup-engagement-agent/README.md#gw-azure-openai-integration). The code path and offline tests document the integration; this submission does not claim a completed live API check.

## GW Azure OpenAI connection

The app uses a shared Azure OpenAI client for Ask AI and Manager Coach. Configuration names, call paths, verification, fallback behavior, and the distinction between configured code and proven live connectivity are documented in the [app README](gallup-engagement-agent/README.md#gw-azure-openai-integration). Keep API credentials in the local ignored `.env` or process environment; do not put them in this repository.
