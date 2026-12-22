from flask import Flask, render_template, request, redirect, url_for, flash, abort
import sqlite3
import datetime
import os
from werkzeug.utils import secure_filename
import numpy as np
from PIL import Image

# --- AI VISION IMPORT (google-genai) ---
try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# --- AUTHENTICATION IMPORTS ---
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from flask_bcrypt import Bcrypt

app = Flask(__name__)
app.secret_key = 'super_secret_cleancity_key'

# ==========================================
# PUT YOUR GEMINI API KEY BELOW (KEEP QUOTES!)
# ==========================================
GEMINI_API_KEY = "AQ.Ab8RN6KQmFv9a3ONHaaOwV72T6SaiCUA4BYHwvpVH_3c1oGHA"

VISION_ENABLED = False
ai_client = None

if HAS_GENAI and GEMINI_API_KEY.strip() and GEMINI_API_KEY != "AQ.Ab8RN6KQmFv9a3ONHaaOwV72T6SaiCUA4BYHwvpVH_3c1oGHA":
    try:
        ai_client = genai.Client(api_key=GEMINI_API_KEY.strip())
        VISION_ENABLED = True
    except Exception as e:
        print("[GEMINI INIT ERROR]", e)
        VISION_ENABLED = False

# --- SETUP UPLOAD FOLDER ---
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- SETUP AUTHENTICATION ---
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'


class User(UserMixin):
    def __init__(self, id, username, is_admin):
        self.id = id
        self.username = username
        self.is_admin = is_admin


@login_manager.user_loader
def load_user(user_id):
    conn = sqlite3.connect("cleancity.db")
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, is_admin FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return User(row[0], row[1], bool(row[2]))
    return None


@app.context_processor
def inject_user():
    return dict(current_user=current_user)


# ==========================================
# 1. SEMANTIC AI VISION PRIORITY ANALYZER
# ==========================================
def analyze_waste_with_gemini(image_path, category_text, description):
    """
    Uses Gemini multimodal vision to understand what is in the image semantically.
    No pixel thresholds. The model decides based on actual waste content.
    """
    try:
        img = Image.open(image_path)

        prompt = f"""
        You are an expert waste inspector for a city. Look at the attached photo carefully.
        Understand the ACTUAL waste content in the image — not pixel brightness.

        Citizen category: "{category_text}"
        Citizen description: "{description}"

        Classify the complaint into exactly ONE priority: High, Medium, or Low.

        Priority definitions:
        - HIGH: Massive amount of garbage, landfill/mountain of waste, illegal dumping over a large area,
          hazardous/medical waste, or a huge overflowing container.
        - MEDIUM: Moderate pile of garbage bags, uncollected waste, overflowing small dustbin,
          bad smell area, or scattered waste that is clearly noticeable but not massive.
        - LOW: Small amount of waste — a few plastic bottles, wrappers, cans, leaves, or minor litter
          scattered on clean ground/grass/roadside.

        Think carefully about the visual evidence and the description.
        Respond in exactly this format:
        PRIORITY: <High|Medium|Low>
        REASON: <one short sentence explaining what you see>
        """

        response = ai_client.models.generate_content(
            model='gemini-2.0-flash',
            contents=[prompt, img]
        )
        text = (response.text or "").strip()
        print(f"[GEMINI VISION] {text}")

        for line in text.splitlines():
            line = line.strip()
            if line.upper().startswith("PRIORITY:"):
                val = line.split(":", 1)[1].strip().capitalize()
                if val in ("High", "Medium", "Low"):
                    return val, text

        return "Medium", "Fallback: could not parse priority from AI response"
    except Exception as e:
        print("[GEMINI VISION ERROR]", e)
        return None, str(e)


def analyze_waste_local_cv(image_path, category_text, description):
    """
    Fallback when Gemini API is unavailable.
    Uses RELATIVE waste-vs-background comparison + text semantics (no absolute hardcoded pixel rules).
    """
    cat = (category_text or "").lower()
    desc = (description or "").lower()
    combined = cat + " " + desc

    # Text-only semantic rules (when no API / no image)
    if not image_path or not os.path.exists(image_path):
        if any(k in combined for k in ["illegal", "dump", "massive", "landfill", "medical", "hazard"]):
            return "High", "Text indicates high-severity waste"
        if any(k in combined for k in ["medical", "smell", "overflow", "uncollected", "bags", "pile"]):
            return "Medium", "Text indicates moderate waste"
        return "Low", "Small/minor waste issue"

    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((160, 160))
        arr = np.array(img, dtype=np.float32) / 255.0

        # Estimate clean background vs non-background (waste) relatively
        quant = (arr * 7).astype(np.int32)
        flat_q = quant[:, :, 0] * 64 + quant[:, :, 1] * 8 + quant[:, :, 2]
        hist = np.bincount(flat_q.flatten(), minlength=512)
        dominant_bin = np.argmax(hist)
        bg_color = arr[flat_q == dominant_bin].mean(axis=0)

        dist = np.sqrt(np.sum((arr - bg_color) ** 2, axis=2))
        waste_mask = dist > 0.25

        # Relative ratio: waste pixels vs total pixels (background normalized)
        waste_ratio = float(np.mean(waste_mask))

        # Compare waste ratio against semantic category cues
        print(f"[LOCAL CV] {os.path.basename(image_path)} relative_waste_ratio={waste_ratio:.2f}")

        if any(k in combined for k in ["illegal", "dump", "landfill", "massive", "medical", "hazard"]):
            return "High", "Category/description indicates high-severity waste"
        if waste_ratio > 0.55:
            return "High", f"Waste covers majority of the frame ({waste_ratio:.0%})"
        if any(k in combined for k in ["smell", "overflow", "uncollected", "bags"]) or waste_ratio > 0.25:
            return "Medium", f"Moderate waste present ({waste_ratio:.0%})"
        return "Low", f"Small amount of waste ({waste_ratio:.0%})"

    except Exception as e:
        print("[LOCAL CV ERROR]", e)
        return "Medium", "Could not analyze image; default Medium"


def analyze_waste(image_path, category_text, description):
    """
    Try Gemini Vision first for semantic understanding.
    Fall back to local relative analyzer only if API is unavailable or fails.
    """
    if VISION_ENABLED and image_path and os.path.exists(image_path):
        priority, reason = analyze_waste_with_gemini(image_path, category_text, description)
        if priority:
            return priority, reason
    return analyze_waste_local_cv(image_path, category_text, description)


# ==========================================
# 2. DATABASE SETUP
# ==========================================
def init_db():
    conn = sqlite3.connect("cleancity.db")
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            is_admin BOOLEAN DEFAULT 0
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            area TEXT NOT NULL,
            category TEXT NOT NULL,
            other_category TEXT,
            location TEXT NOT NULL,
            latitude REAL,
            longitude REAL,
            description TEXT NOT NULL,
            status TEXT DEFAULT 'Pending',
            priority TEXT DEFAULT 'Low',
            photo TEXT,
            date_submitted TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    conn.commit()
    conn.close()


# ==========================================
# 3. AUTHENTICATION ROUTES
# ==========================================
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')

        conn = sqlite3.connect("cleancity.db")
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT COUNT(*) FROM users")
            is_admin = 1 if cursor.fetchone()[0] == 0 else 0
            cursor.execute(
                "INSERT INTO users (username, password, is_admin) VALUES (?, ?, ?)",
                (username, hashed_password, is_admin)
            )
            conn.commit()
            flash("Account created! Please log in.", "success")
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash("Username already exists.", "danger")
        finally:
            conn.close()
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        conn = sqlite3.connect("cleancity.db")
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        user_data = cursor.fetchone()
        conn.close()

        if user_data and bcrypt.check_password_hash(user_data[2], password):
            user = User(id=user_data[0], username=user_data[1], is_admin=bool(user_data[3]))
            login_user(user)
            return redirect(url_for('home'))
        else:
            flash("Invalid username or password.", "danger")
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))


# ==========================================
# 4. MAIN WEB ROUTES
# ==========================================
@app.route("/", methods=["GET", "POST"])
@login_required
def home():
    message = ""
    if request.method == "POST":
        area = request.form.get("area")
        category = request.form.get("category")
        other_category = request.form.get("other_category")
        location = request.form.get("location")
        latitude = request.form.get("latitude")
        longitude = request.form.get("longitude")
        description = request.form.get("description")

        final_category = other_category if category == "Other" else category

        photo = request.files.get("photo")
        filename = None
        image_path = None
        if photo and photo.filename != "":
            filename = secure_filename(photo.filename)
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            photo.save(image_path)

        priority, reason = analyze_waste(image_path, final_category, description)

        conn = sqlite3.connect("cleancity.db")
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO complaints 
            (user_id, area, category, other_category, location, latitude, longitude, 
             description, priority, photo, date_submitted, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now', 'localtime'), 'Pending')
        """, (current_user.id, area, category, other_category, location, latitude,
              longitude, description, priority, filename))
        conn.commit()
        conn.close()

        message = f"Complaint submitted! AI vision predicted priority: {priority}"

    return render_template("index.html", message=message)


@app.route("/admin")
@login_required
def admin():
    search_location = request.args.get('search_location', '')

    conn = sqlite3.connect("cleancity.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    if current_user.is_admin:
        if search_location:
            cursor.execute("SELECT * FROM complaints WHERE location LIKE ? ORDER BY id DESC", ('%' + search_location + '%',))
        else:
            cursor.execute("SELECT * FROM complaints ORDER BY id DESC")
    else:
        if search_location:
            cursor.execute("SELECT * FROM complaints WHERE user_id = ? AND location LIKE ? ORDER BY id DESC", (current_user.id, '%' + search_location + '%'))
        else:
            cursor.execute("SELECT * FROM complaints WHERE user_id = ? ORDER BY id DESC", (current_user.id,))

    complaints = cursor.fetchall()

    if current_user.is_admin:
        cursor.execute("SELECT COUNT(*) FROM complaints")
    else:
        cursor.execute("SELECT COUNT(*) FROM complaints WHERE user_id = ?", (current_user.id,))
    total_complaints = cursor.fetchone()[0]

    processed_complaints = []
    today = datetime.datetime.now()

    for complaint in complaints:
        c_dict = dict(complaint)
        if c_dict['date_submitted']:
            submitted_date = datetime.datetime.strptime(c_dict['date_submitted'], "%Y-%m-%d %H:%M:%S")
            c_dict['days_pending'] = (today - submitted_date).days
        else:
            c_dict['days_pending'] = 0

        if c_dict['status'] != 'Resolved':
            eval_category = c_dict['other_category'] if c_dict['category'] == 'Other' and c_dict['other_category'] else c_dict['category']
            stored_img_path = os.path.join(app.config['UPLOAD_FOLDER'], c_dict['photo']) if c_dict['photo'] else None
            updated_priority, _ = analyze_waste(stored_img_path, eval_category, c_dict['description'])
            c_dict['priority'] = updated_priority
            cursor.execute(
                "UPDATE complaints SET priority = ? WHERE id = ?",
                (updated_priority, c_dict['id'])
            )

        processed_complaints.append(c_dict)

    conn.commit()
    conn.close()

    return render_template("admin.html", complaints=processed_complaints, total_complaints=total_complaints)


@app.route("/update_status/<int:complaint_id>", methods=["POST"])
@login_required
def update_status(complaint_id):
    if not getattr(current_user, "is_admin", False):
        return "Access Denied", 403

    new_status = request.form.get("status")
    conn = sqlite3.connect("cleancity.db")
    cursor = conn.cursor()
    cursor.execute("UPDATE complaints SET status = ? WHERE id = ?", (new_status, complaint_id))
    conn.commit()
    conn.close()
    return redirect(url_for("admin"))


if __name__ == "__main__":
    init_db()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)