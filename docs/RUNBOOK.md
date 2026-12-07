<!-- FILE: docs/RUNBOOK.md -->
# Runbook

Operational procedures for running, monitoring, and recovering
CybersecurityEDA. Read this before touching a production deployment.

The runbook assumes the repository is checked out at the path referenced
by the `.env` file, and that `data/raw/` contains the ten CIC-IDS2018
CSVs.

---

## 1. First-time setup

```bash
# 1. Clone and enter the repo.
git clone <repo-url> CybersecurityEDA
cd CybersecurityEDA

# 2. Create the environment (pick one).
python -m venv .venv && source .venv/bin/activate    # venv
# or: conda env create -f environment.yml && conda activate ceda

# 3. Install pinned dependencies.
pip install -r requirements.txt

# 4. Copy the environment template.
cp .env.example .env

# 5. Place the ten raw CSVs in data/raw/.
ls data/raw/ | wc -l        # must print 10

# 6. Run the full pipeline end-to-end.
make all