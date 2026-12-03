# 06 -- Windows Setup & Verification Guide

## 1. Prerequisites & System Requirements
- Windows 10 (1903+) or Windows 11
- ~15 GB free disk space (`min_free_gb: 10` enforced by `clipper.py`)
- Antigravity IDE & CLI installed

## 2. Step-by-Step Installation (PowerShell)

### Step 1: Install Core CLI Dependencies
Run in **PowerShell** (or execute `scripts\bootstrap_windows.ps1`):
```powershell
winget install --id Python.Python.3.12 -e
winget install --id yt-dlp.yt-dlp -e
winget install --id DenoLand.Deno -e
winget install --id Gyan.FFmpeg -e
```
Restart your terminal so `python`, `yt-dlp`, `deno`, and `ffmpeg` are available on `PATH`.

### Step 2: Verify FFmpeg Filters (`libass` + `libx264`)
```powershell
ffmpeg -filters | findstr " ass "
ffmpeg -encoders | findstr " libx264 "
```
Both commands must return a matching line.

### Step 3: Run the Offline Self-Test
```powershell
cd clipper
python test_clipper.py
```
Expected output:
```text
ALL CHECKS PASSED
```
*(This validates SQLite WAL setup, overlap/duration guardrails, JSON3/SRT parsing, `crop` and `blur` FFmpeg renders, `replace`, and atomic upload claiming.)*

### Step 4: Configure YouTube Upload Credentials (For `upload.py`)
1. Install the Google API client packages:
   ```powershell
   pip install google-api-python-client google-auth-oauthlib
   ```
2. In **Google Cloud Console**:
   - Create or select a project and enable **YouTube Data API v3**.
   - Configure the **OAuth consent screen** (External -> add your Google account as a Test User).
   - Create **Credentials -> OAuth client ID -> Application type: Desktop app**.
   - Download the JSON file and save it as `clipper\client_secret.json`.
3. On your first `python upload.py` run, a browser window will open to authorize your channel and save `clipper\token.json`.

### Step 5: Optional -- Configure `whisper.cpp` (Only Needed for Live Streams)
VODs use `python clipper.py subs <id>` (YouTube captions) and do **not** need Whisper. If you record live streams (`record` + `add-file`), download a prebuilt Windows CPU binary of `whisper.cpp` (`whisper-cli.exe`) and a compact GGML model (`ggml-base.en.bin` or `ggml-small.en.bin`, ~150-480 MB RAM), then set their paths in `clipper\config.json`:
```json
"whisper_exe": "C:\\tools\\whisper\\whisper-cli.exe",
"whisper_model": "C:\\tools\\whisper\\ggml-base.en.bin"
```

### Step 6: Optional -- Set `GEMINI_API_KEY` (Only Needed for `pick --api`)
If you prefer calling the Gemini API directly instead of having Antigravity IDE/CLI generate `picks<N>.json`:
```powershell
[System.Environment]::SetEnvironmentVariable("GEMINI_API_KEY", "YOUR_KEY_HERE", "User")
```