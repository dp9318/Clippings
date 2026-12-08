#!/usr/bin/env python3
"""Upload approved clips to YouTube as private (optionally scheduled).
pip install google-api-python-client google-auth-oauthlib
Put your OAuth 'Desktop app' client file next to this script as client_secret.json."""
import sys
from pathlib import Path
from clipper import CFG, ROOT, db, set_clip, sha256

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def service():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build
    tok = ROOT / "token.json"
    cred = Credentials.from_authorized_user_file(str(tok), SCOPES) if tok.exists() else None
    if not cred or not cred.valid:
        if cred and cred.expired and cred.refresh_token:
            cred.refresh(Request())  # if this fails, delete token.json and sign in again
        else:
            cred = InstalledAppFlow.from_client_secrets_file(
                str(ROOT / "client_secret.json"), SCOPES).run_local_server(port=0)
        tok.write_text(cred.to_json(), encoding="utf-8")
    return build("youtube", "v3", credentials=cred)


def claim(cid):
    """approved -> uploading, atomically, so the same clip cannot be sent twice."""
    with db() as con:
        return con.execute("UPDATE clips SET status='uploading' WHERE id=? AND status='approved' "
                           "AND youtube_id IS NULL", (cid,)).rowcount == 1


def verify_clip_file(c):
    """Return True if the clip's output file exists and matches its recorded sha256."""
    p = c["out_path"]
    if not p or not Path(p).is_file():
        print(f"clip {c['id']}: file missing ({p}), skipped (run: clipper.py replace)")
        return False
    if sha256(p) != c["sha256"]:
        print(f"clip {c['id']}: file changed since render, skipped (run: clipper.py replace)")
        return False
    return True


def main():
    from googleapiclient.http import MediaFileUpload
    with db() as con:
        stuck = [r["id"] for r in con.execute("SELECT id FROM clips WHERE status='uploading'")]
        todo = con.execute("SELECT * FROM clips WHERE status='approved' ORDER BY id").fetchall()
    if stuck:
        print(f"Check YouTube Studio for clips {stuck}: an earlier upload ended without a result. "
              "They are not retried automatically.")
    if not todo:
        return print("Nothing approved.")
    yt = service()
    for c in todo:
        if not verify_clip_file(c):
            continue
        if not claim(c["id"]):
            continue
        status = {"privacyStatus": "private",  # always explicit: omitting it can publish publicly
                  "selfDeclaredMadeForKids": CFG["made_for_kids"]}
        if c["publish_at"]:
            status["publishAt"] = c["publish_at"]
        body = {"snippet": {"title": c["title"], "description": c["hook"] or "", "categoryId": "22"},
                "status": status,
                "paidProductPlacementDetails": {"hasPaidProductPlacement": CFG["paid_promotion"]}}
        try:
            req = yt.videos().insert(part="snippet,status,paidProductPlacementDetails", body=body,
                                     media_body=MediaFileUpload(c["out_path"], mimetype="video/mp4",
                                                                chunksize=8 * 1024 * 1024, resumable=True))
            res = None
            while res is None:
                _, res = req.next_chunk(num_retries=5)
            set_clip(c["id"], status="uploaded", youtube_id=res["id"], error=None)
            print(f"clip {c['id']} uploaded: {res['id']}")
        except Exception as ex:  # outcome unknown: leave as 'uploading' for a manual check
            set_clip(c["id"], error=str(ex)[:500])
            print(f"clip {c['id']} upload error: {ex}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
