# CleanCity integrated project

## Run
1. Install Python 3.10+.
2. Open a terminal in this folder.
3. Run `pip install -r requirements.txt`.
4. Run `python app.py`.
5. Open http://127.0.0.1:5000/ for citizen submissions.
6. Open http://127.0.0.1:5000/admin for the admin dashboard.

## Data handling
- `cleancity.db` contains the existing CleanCity demo complaints and new citizen submissions.
- `dataset/bbmp_solid_waste_2024.csv` is the supplied historical 2024 BBMP grievance extract.
- On startup, the CSV is imported once into the separate `bbmp_historical` table.
- BBMP historical records are not displayed as live citizen submissions and are not a live BBMP API feed.
- New citizen submissions are stored immediately in SQLite and shown on the admin page. The dashboard polls every five seconds.

## Priority model limitation
The provided BBMP CSV does not contain High/Medium/Low priority labels. `ml_model.py` therefore uses a small, explicit starter-policy training set to demonstrate a scikit-learn Decision Tree. Its output is provisional, not a validated model trained on labelled BBMP outcomes. Replace the starter examples with expert-reviewed labelled complaints before relying on model accuracy.

## Database
The app migrates the existing `complaints` table by adding `predicted_priority`, `created_at`, `photo_filename`, and `source` if missing. Existing complaint records are preserved. Only `predicted_priority` is used for the predicted class; no `final_priority` field is created.

## Important deployment notes
- The included Flask development server is for local testing only.
- Change `CLEANCITY_SECRET` and use a production WSGI server before deployment.
- Add authentication to `/admin` before exposing the site publicly.
