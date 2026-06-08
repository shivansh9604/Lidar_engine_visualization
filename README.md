📡 LiDAR VIZ — PRL Atmospheric Dashboard
Full-stack web application for EARLINET LiDAR data analysis. React frontend + Flask REST API backend + SQLite database.

📁 Project Structure
lidar-app/
├── backend/
│   ├── app.py              ← Flask API + LiDAR algorithm
│   ├── requirements.txt    ← Python dependencies
│   ├── lidar.db            ← SQLite database (auto-created)
│   └── uploads/            ← Uploaded LiDAR files (auto-created)
├── frontend/
│   ├── src/
│   │   ├── App.jsx         ← Full React UI (all pages & components)
│   │   ├── api.js          ← All backend API calls
│   │   └── main.jsx        ← React entry point
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── .vscode/
│   ├── tasks.json          ← VS Code build tasks
│   └── launch.json         ← Debug configuration
├── start.bat               ← Windows one-click launcher
├── start.sh                ← Mac/Linux one-click launcher
└── lidar-viz.code-workspace
🚀 Quick Start
Prerequisites
Python 3.10+ (python --version)
Node.js 18+ (node --version)
npm 9+ (npm --version)
Option A — One-click launch (recommended)
Windows:

Double-click  start.bat
Mac / Linux:

chmod +x start.sh
./start.sh
Then open http://localhost:5173 in your browser.

Option B — Manual (two terminals)
Terminal 1 — Backend:

cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt
python app.py
Terminal 2 — Frontend:

cd frontend
npm install
npm run dev
Option C — VS Code tasks
Open lidar-viz.code-workspace in VS Code
Press Ctrl+Shift+B (or Cmd+Shift+B on Mac)
Select "Start Full App"
🔑 Default Login Credentials
Role	Email	Password
Admin	admin@prl.res.in	admin123
User	user@prl.res.in	user123
The first registered user is automatically made admin. Subsequent registrations become regular users.

🔌 API Endpoints
Method	URL	Auth	Description
GET	/health	—	Backend health check
POST	/api/auth/register	—	Create account
POST	/api/auth/login	—	Login → JWT token
GET	/api/auth/me	JWT	Current user info
GET	/api/users	Admin	List all users
PATCH	/api/users/:id	Admin	Update user (role/active/lab)
GET	/api/files	JWT	List files (role-filtered)
POST	/api/files/upload	Admin	Upload LiDAR file
DELETE	/api/files/:id	Admin	Delete file
GET	/api/files/:id/process	JWT	Process file → chart data
POST	/api/permissions	Admin	Grant/revoke file access
GET	/api/access-log	Admin	Access audit log
POST	/process	JWT	Process raw file upload
📊 Database Schema (SQLite)
Table	Purpose
users	User accounts (name, email, role, lab)
data_files	Uploaded LiDAR files metadata
file_access	User ↔ file access permissions
access_log	Audit trail of grant/revoke actions
🧪 How the LiDAR Algorithm Works
The backend (app.py) implements the full EARLINET processing pipeline:

File Loading — Supports .00C, .00X, .00R, .30C, .30X, .30R, .nc, .h5, .txt, .csv
Wavelength Detection — Auto-detected from filename (532/1047/355 nm)
Background Subtraction — Iterative molecular-weighted fit
Fernald Inversion — 10-iteration Klett-Fernald with cloud-aware calibration
Cloud Detection — Multi-scale ratio + d²logS method (min altitude 2.5 km)
BLH Detection — d²logS inflection + β_aer cross-check (< 100 m error)
AOD Calculation — Column integral with Sa sensitivity (±10–25% for AOD ≤ 0.3)
Chart outputs:
Backscatter — Aerosol β_aer profile vs altitude
RCS — Range-corrected signal
SNR — Signal-to-noise ratio profile
Extinction — α_aer (km⁻¹) profile
Ext + BLH — Extinction with boundary layer height marker
Time Series — 24-hour backscatter evolution
AOD — Aerosol optical depth diurnal cycle
Raw Profile — Raw signal counts
⚠️ Troubleshooting
"Backend OFFLINE" shown in dashboard:

Make sure python app.py is running in the backend/ folder
Check that port 5000 is not blocked by firewall
npm install fails:

Ensure Node.js 18+ is installed: node --version
pip install fails:

Ensure Python 3.10+ is installed: python --version
On some systems use python3 instead of python
Port already in use:

Backend default port: 5000 (change port=5000 in app.py)
Frontend default port: 5173 (change in vite.config.js)
File upload fails:

Max file size is 512 MB (configurable in app.py: MAX_CONTENT_LENGTH)
Supported formats: .00C .00X .00R .30C .30X .30R .nc .h5 .txt .csv
🏗️ Architecture
Browser (React + Vite)
        │  HTTP/JSON  (JWT Bearer token)
        ▼
  Flask REST API  ←──────── LiDAR Algorithm
        │
        ├── SQLite DB  (users, files, permissions)
        └── uploads/   (raw .00C files on disk)
