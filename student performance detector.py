import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import calendar
import datetime
import json
import os

DEFAULT_SUBJECTS = ["Tamil", "Mathematics", "Science", "English", "Computer Science"]
DEFAULT_CODES    = ["TAM",   "MAT",         "SCI",     "ENG",     "CSC"]
MAX_MARK = 100

THEMES = {
    "Dark": {
        "BG":         "#0D1117",
        "BG2":        "#161B22",
        "BG3":        "#1C2330",
        "BG4":        "#21262D",
        "ACCENT":     "#58A6FF",
        "ACCENT2":    "#3FB950",
        "PURPLE":     "#BC8CFF",
        "GREEN":      "#3FB950",
        "RED":        "#F85149",
        "YELLOW":     "#E3B341",
        "TEXT":       "#F0F6FC",
        "TEXT2":      "#8B949E",
        "TEXT3":      "#484F58",
        "BORDER":     "#30363D",
        "NAV":        "#0D1117",
        "NAVBDR":     "#21262D",
        "NAV_ACTIVE": "#1A2332",
        "SEL_BG":     "#1A3050",
        "ATT_P":      "#1A3D28",
        "ATT_A":      "#3D1A1A",
        "ATT_L":      "#3D3019",
        "LINE_DIM":   "#5C4B1A",
    },
    "Light": {
        "BG":         "#F6F8FA",
        "BG2":        "#FFFFFF",
        "BG3":        "#F0F2F5",
        "BG4":        "#E8EDF2",
        "ACCENT":     "#0969DA",
        "ACCENT2":    "#1A7F37",
        "PURPLE":     "#6639BA",
        "GREEN":      "#1A7F37",
        "RED":        "#CF222E",
        "YELLOW":     "#9A6700",
        "TEXT":       "#1F2328",
        "TEXT2":      "#656D76",
        "TEXT3":      "#AFB8C1",
        "BORDER":     "#D0D7DE",
        "NAV":        "#24292F",
        "NAVBDR":     "#30363D",
        "NAV_ACTIVE": "#2D3A47",
        "SEL_BG":     "#C8DAEF",
        "ATT_P":      "#CCEED6",
        "ATT_A":      "#FADADD",
        "ATT_L":      "#FEF0CC",
        "LINE_DIM":   "#C9A227",
    },
}

def build_model():
    rng   = np.random.default_rng(0)
    n     = 400
    att   = rng.integers(40, 100, n).astype(float)
    hrs   = rng.uniform(0.5, 8, n)
    marks = rng.integers(30, 100, n).astype(float)
    asgn  = rng.integers(30, 100, n).astype(float)
    score = 0.3*att + 5*hrs + 0.3*marks + 0.1*asgn
    y     = (score > score.mean()).astype(int)
    X     = np.column_stack([att, hrs, marks, asgn])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    sc    = StandardScaler()
    mdl   = LogisticRegression(random_state=42, max_iter=500)
    mdl.fit(sc.fit_transform(Xtr), ytr)
    yp    = mdl.predict(sc.transform(Xte))
    metrics = {
        "Accuracy":  accuracy_score(yte, yp),
        "Precision": precision_score(yte, yp),
        "Recall":    recall_score(yte, yp),
        "F1 Score":  f1_score(yte, yp),
    }
    return mdl, sc, metrics

MODEL, SCALER, ML_METRICS = build_model()
ML_FEATURES = ["Attendance", "Study Hrs/Day", "Prev Marks", "Assignment"]

def ml_predict(att, hrs, marks, asgn):
    inp   = np.array([[att, hrs, marks, asgn]])
    inp_s = SCALER.transform(inp)
    pred  = MODEL.predict(inp_s)[0]
    prob  = MODEL.predict_proba(inp_s)[0]
    return ("PASS" if pred == 1 else "FAIL"), prob[1], prob[0]

def calc_grade(avg):
    if avg >= 90: return "A+"
    if avg >= 75: return "A"
    if avg >= 60: return "B"
    if avg >= 50: return "C"
    return "Fail"

def get_tips(att, hrs, marks, asgn):
    tips = []
    if att  < 60: tips.append("Attendance is critically low — aim for >= 75%")
    if hrs  < 2:  tips.append("Increase daily study time to at least 2 hours")
    if marks< 50: tips.append("Revisit core concepts and schedule regular revision")
    if asgn < 50: tips.append("Complete pending assignments to improve scores")
    return tips

FN       = "Segoe UI"
FN_MONO  = "Consolas"
FN_BOLD  = ("Segoe UI", 10, "bold")
FN_TITLE = ("Segoe UI", 13, "bold")
FN_H1    = ("Segoe UI", 22, "bold")
FN_H2    = ("Segoe UI", 15, "bold")
FN_SMALL = ("Segoe UI", 9)
FN_DATA  = ("Consolas", 10)

def grade_color(g, T):
    return {
        "A+": T["GREEN"], "A": T["ACCENT2"], "B": T["ACCENT"],
        "C": T["YELLOW"], "Fail": T["RED"]
    }.get(g, T["TEXT"])


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Student Performance Detector")
        self.geometry("1280x760")
        self.minsize(1100, 640)
        self.current_theme = "Dark"
        self._T = THEMES["Dark"]
        self.roster          = []
        self.progress        = {}
        self.attendance_data = {}
        self.subjects        = list(DEFAULT_SUBJECTS)
        self.subject_codes   = list(DEFAULT_CODES)
        self._active_page    = "🏠  Dashboard"
        self._build_ui()

    @property
    def T(self): return self._T
    @T.setter
    def T(self, v): self._T = v

    # ── BUILD SKELETON ─────────────────────────────────────────
    def _build_ui(self):
        T = self.T
        self.configure(bg=T["BG"])

        # ── SIDEBAR (fixed width outer shell) ─────────────────
        self.sidebar = tk.Frame(self, bg=T["NAV"], width=220)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        # Logo area (always visible, not scrolled)
        logo_frame = tk.Frame(self.sidebar, bg=T["NAV"], pady=20, padx=20)
        logo_frame.pack(fill="x", side="top")
        tk.Label(logo_frame, text="◈", font=("Segoe UI", 28, "bold"),
                 fg=T["ACCENT"], bg=T["NAV"]).pack(anchor="w")
        tk.Label(logo_frame, text="Student\nPerformance", font=("Segoe UI", 12, "bold"),
                 fg=T["TEXT"], bg=T["NAV"], justify="left").pack(anchor="w")
        tk.Label(logo_frame, text="Detector Pro", font=("Segoe UI", 9),
                 fg=T["TEXT2"], bg=T["NAV"]).pack(anchor="w")

        tk.Frame(self.sidebar, bg=T["NAVBDR"], height=1).pack(fill="x", padx=16, pady=(0, 4), side="top")

        # Bottom strip (theme + alert — always visible, not scrolled)
        bottom_strip = tk.Frame(self.sidebar, bg=T["NAV"])
        bottom_strip.pack(side="bottom", fill="x")
        tk.Frame(bottom_strip, bg=T["NAVBDR"], height=1).pack(fill="x", padx=16, pady=(6, 4))
        self.theme_btn = tk.Button(
            bottom_strip,
            text="☀  Light Mode" if self.current_theme == "Dark" else "☾  Dark Mode",
            font=("Segoe UI", 9), bg=T["NAV"], fg=T["TEXT2"],
            relief="flat", anchor="w", padx=20, pady=8,
            cursor="hand2", bd=0, command=self._toggle_theme
        )
        self.theme_btn.pack(fill="x")
        self.alert_lbl = tk.Label(bottom_strip, text="",
                                  font=("Segoe UI", 9), fg=T["RED"],
                                  bg=T["NAV"], wraplength=190, justify="left")
        self.alert_lbl.pack(anchor="w", padx=20, pady=(2, 8))

        # ── SCROLLABLE NAV AREA (no visible scrollbar) ────────
        nav_canvas = tk.Canvas(self.sidebar, bg=T["NAV"], highlightthickness=0)
        nav_canvas.pack(side="left", fill="both", expand=True)

        self._nav_inner = tk.Frame(nav_canvas, bg=T["NAV"])
        self._nav_win   = nav_canvas.create_window((0, 0), window=self._nav_inner, anchor="nw")

        def _on_nav_configure(e):
            nav_canvas.configure(scrollregion=nav_canvas.bbox("all"))
        def _on_canvas_resize(e):
            nav_canvas.itemconfig(self._nav_win, width=e.width)

        self._nav_inner.bind("<Configure>", _on_nav_configure)
        nav_canvas.bind("<Configure>", _on_canvas_resize)

        # ── Smooth scroll: mouse wheel + two-finger trackpad ──
        def _nav_scroll(e):
            # Windows / macOS: e.delta; Linux: Button-4/5
            if e.delta:
                nav_canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

        def _bind_scroll(widget):
            """Recursively bind scroll to every child so two-finger swipe works anywhere."""
            widget.bind("<MouseWheel>",  _nav_scroll, add="+")
            widget.bind("<Button-4>",    lambda e: nav_canvas.yview_scroll(-1, "units"), add="+")
            widget.bind("<Button-5>",    lambda e: nav_canvas.yview_scroll( 1, "units"), add="+")
            for child in widget.winfo_children():
                _bind_scroll(child)

        # Bind now and again after nav items are built
        nav_canvas.bind("<MouseWheel>", _nav_scroll, add="+")
        nav_canvas.bind("<Button-4>",   lambda e: nav_canvas.yview_scroll(-1, "units"), add="+")
        nav_canvas.bind("<Button-5>",   lambda e: nav_canvas.yview_scroll( 1, "units"), add="+")
        # Store so we can call after building buttons
        self._nav_canvas      = nav_canvas
        self._bind_nav_scroll = _bind_scroll

        # Nav sections inside scrollable inner frame
        self.nav_btns = {}
        sections = {
            "OVERVIEW": ["🏠  Dashboard"],
            "STUDENTS": ["➕  Add Student", "📝  Edit Student", "📋  Roster", "🏆  Leaderboard"],
            "ANALYSIS": ["🔮  ML Predictor", "🧪  What-If", "📈  Progress"],
            "MANAGE":   ["📅  Attendance", "📦  Batch Upload", "🏷️  Subjects"],
        }
        for section, items in sections.items():
            tk.Label(self._nav_inner, text=section, font=("Segoe UI", 8, "bold"),
                     fg=T["TEXT3"], bg=T["NAV"]).pack(anchor="w", padx=20, pady=(14, 4))
            for item in items:
                b = tk.Button(
                    self._nav_inner, text=item,
                    font=("Segoe UI", 10),
                    bg=T["NAV"], fg=T["TEXT2"],
                    relief="flat", anchor="w",
                    padx=20, pady=8, cursor="hand2", bd=0,
                    activebackground=T["BG4"],
                    activeforeground=T["TEXT"],
                    command=lambda n=item: self._switch(n)
                )
                b.pack(fill="x")
                self.nav_btns[item] = b

        # Extra bottom padding
        tk.Label(self._nav_inner, text="", bg=T["NAV"], height=2).pack()

        # Bind scroll to all nav children (so two-finger swipe works on buttons too)
        self._bind_nav_scroll(self._nav_inner)

        # ── MAIN AREA ─────────────────────────────────────────
        self.main_area = tk.Frame(self, bg=T["BG"])
        self.main_area.pack(side="left", fill="both", expand=True)

        self.header_bar = tk.Frame(self.main_area, bg=T["BG2"], height=56)
        self.header_bar.pack(fill="x")
        self.header_bar.pack_propagate(False)

        self.header_title = tk.Label(self.header_bar, text="Dashboard",
                                     font=("Segoe UI", 14, "bold"),
                                     fg=T["TEXT"], bg=T["BG2"])
        self.header_title.pack(side="left", padx=24, pady=0)

        self.header_sub = tk.Label(self.header_bar, text="",
                                   font=("Segoe UI", 10),
                                   fg=T["TEXT2"], bg=T["BG2"])
        self.header_sub.pack(side="left", padx=4)

        tk.Frame(self.main_area, bg=T["BORDER"], height=1).pack(fill="x")

        self.content = tk.Frame(self.main_area, bg=T["BG"])
        self.content.pack(fill="both", expand=True)

        self._switch("🏠  Dashboard")

    # ── NAV SWITCH ─────────────────────────────────────────────
    def _switch(self, name):
        T = self.T
        self._active_page = name

        for w in self.content.winfo_children():
            w.destroy()

        for n, b in self.nav_btns.items():
            if n == name:
                b.config(bg=T["NAV_ACTIVE"], fg=T["ACCENT"], font=("Segoe UI", 10, "bold"))
            else:
                b.config(bg=T["NAV"], fg=T["TEXT2"], font=("Segoe UI", 10))

        clean = name.strip()
        self.header_title.config(text=clean.split("  ")[-1] if "  " in clean else clean)

        page_subs = {
            "🏠  Dashboard":     f"{len(self.roster)} students enrolled",
            "➕  Add Student":   "Fill in the form below to register a new student",
            "📝  Edit Student":  "Select a student to update their records",
            "📋  Roster":        f"All {len(self.roster)} students · search, filter & export",
            "🏆  Leaderboard":   "Ranked by average marks",
            "🔮  ML Predictor":  "Logistic regression · trained on synthetic dataset",
            "🧪  What-If":       "Explore how changing one variable shifts pass probability",
            "📈  Progress":      "Track average marks over time",
            "📅  Attendance":    "Click a date to cycle Present → Absent → Leave",
            "📦  Batch Upload":  "Import multiple students from a CSV file",
            "🏷️  Subjects":      "Rename subjects and assign short codes",
        }
        self.header_sub.config(text=page_subs.get(name, ""))

        pages = {
            "🏠  Dashboard":    self._page_dashboard,
            "➕  Add Student":  self._page_add,
            "📝  Edit Student": self._page_edit,
            "📋  Roster":       self._page_roster,
            "🏆  Leaderboard":  self._page_leaderboard,
            "🔮  ML Predictor": self._page_ml,
            "🧪  What-If":      self._page_whatif,
            "📈  Progress":     self._page_progress,
            "📅  Attendance":   self._page_attendance,
            "📦  Batch Upload": self._page_batch,
            "🏷️  Subjects":     self._page_subjects,
        }
        pages[name]()
        self._update_alerts()

    # ── THEME TOGGLE ───────────────────────────────────────────
    def _toggle_theme(self):
        self.current_theme = "Light" if self.current_theme == "Dark" else "Dark"
        self.T = THEMES[self.current_theme]
        for w in self.winfo_children():
            w.destroy()
        self.nav_btns = {}
        self._build_ui()

    # ── ALERTS ─────────────────────────────────────────────────
    def _update_alerts(self):
        low = [s for s in self.roster
               if s["attendance"] < 60 or s["average"] < 50 or s["ml_pred"] == "FAIL"]
        if low:
            self.alert_lbl.config(
                text=f"⚠  {len(low)} student(s) need attention",
                fg=self.T["RED"])
        else:
            n = len(self.roster)
            self.alert_lbl.config(
                text=f"✓  All {n} student(s) on track" if n else "",
                fg=self.T["GREEN"])

    # ── SUBJECT LABEL ──────────────────────────────────────────
    def _subject_label(self, i):
        name = self.subjects[i]
        code = self.subject_codes[i] if i < len(self.subject_codes) else ""
        return f"{name} ({code})" if code else name

    # ── WIDGET FACTORY ─────────────────────────────────────────
    def _scrollable(self, parent=None):
        T = self.T
        parent = parent or self.content
        canvas = tk.Canvas(parent, bg=T["BG"], highlightthickness=0)
        inner  = tk.Frame(canvas, bg=T["BG"])
        win    = canvas.create_window((0, 0), window=inner, anchor="nw")

        def _on_inner_cfg(e):
            canvas.configure(scrollregion=canvas.bbox("all"))
        def _on_canvas_cfg(e):
            canvas.itemconfig(win, width=e.width)

        inner.bind("<Configure>", _on_inner_cfg)
        canvas.bind("<Configure>", _on_canvas_cfg)
        canvas.pack(fill="both", expand=True)

        def _scroll(e):
            if e.delta:
                canvas.yview_scroll(int(-1 * (e.delta / 120)), "units")

        def _bind_all(widget):
            widget.bind("<MouseWheel>", _scroll, add="+")
            widget.bind("<Button-4>",   lambda e: canvas.yview_scroll(-1, "units"), add="+")
            widget.bind("<Button-5>",   lambda e: canvas.yview_scroll( 1, "units"), add="+")
            for child in widget.winfo_children():
                _bind_all(child)

        canvas.bind("<MouseWheel>", _scroll, add="+")
        canvas.bind("<Button-4>",   lambda e: canvas.yview_scroll(-1, "units"), add="+")
        canvas.bind("<Button-5>",   lambda e: canvas.yview_scroll( 1, "units"), add="+")

        # Re-bind whenever new widgets are added to inner
        inner.bind("<Configure>", lambda e: (_on_inner_cfg(e), _bind_all(inner)), add="+")
        return inner

    def _card(self, parent, padx=20, pady=16, bg=None):
        T = self.T
        bg = bg or T["BG2"]
        return tk.Frame(parent, bg=bg,
            highlightthickness=1, highlightbackground=T["BORDER"],
            padx=padx, pady=pady)

    def _section_label(self, parent, text, sub=None):
        T = self.T
        f = tk.Frame(parent, bg=T["BG"]); f.pack(fill="x", padx=24, pady=(20, 4))
        tk.Label(f, text=text, font=("Segoe UI", 11, "bold"),
                 fg=T["TEXT"], bg=T["BG"]).pack(anchor="w")
        if sub:
            tk.Label(f, text=sub, font=("Segoe UI", 9),
                     fg=T["TEXT2"], bg=T["BG"]).pack(anchor="w")
        tk.Frame(parent, bg=T["BORDER"], height=1).pack(fill="x", padx=24, pady=(0, 8))

    def _label(self, parent, text, font=None, fg=None, bg=None, **kw):
        T = self.T
        return tk.Label(parent, text=text,
            font=font or ("Segoe UI", 10),
            fg=fg or T["TEXT"],
            bg=bg or T["BG2"], **kw)

    def _btn(self, parent, text, cmd, color=None, fg="white", small=False, **kw):
        T = self.T
        font = ("Segoe UI", 9, "bold") if small else ("Segoe UI", 10, "bold")
        px = 8 if small else 14
        py = 4 if small else 7
        return tk.Button(parent, text=text, command=cmd,
            bg=color or T["ACCENT"], fg=fg,
            font=font, relief="flat", cursor="hand2",
            padx=px, pady=py, bd=0,
            activebackground=T["BG4"], **kw)

    def _ghost_btn(self, parent, text, cmd, **kw):
        T = self.T
        return tk.Button(parent, text=text, command=cmd,
            bg=T["BG3"], fg=T["TEXT2"],
            font=("Segoe UI", 9), relief="flat", cursor="hand2",
            padx=10, pady=5, bd=0,
            highlightthickness=1, highlightbackground=T["BORDER"],
            activebackground=T["BG4"], **kw)

    def _entry(self, parent, var, width=22, placeholder=""):
        T = self.T
        e = tk.Entry(parent, textvariable=var, width=width,
            bg=T["BG3"], fg=T["TEXT"], insertbackground=T["TEXT"],
            relief="flat", font=("Segoe UI", 10),
            highlightthickness=1,
            highlightbackground=T["BORDER"],
            highlightcolor=T["ACCENT"])
        return e

    def _spin(self, parent, var, lo, hi):
        T = self.T
        inc = 0.5 if isinstance(lo, float) else 1
        return tk.Spinbox(parent, from_=lo, to=hi, increment=inc,
            textvariable=var, width=9,
            bg=T["BG3"], fg=T["TEXT"],
            insertbackground=T["TEXT"],
            buttonbackground=T["BG3"],
            relief="flat", font=("Segoe UI", 10),
            highlightthickness=1,
            highlightbackground=T["BORDER"],
            highlightcolor=T["ACCENT"])

    def _stat_card(self, parent, title, value, color=None, icon=""):
        T = self.T
        f = tk.Frame(parent, bg=T["BG2"],
            highlightthickness=1, highlightbackground=T["BORDER"],
            padx=18, pady=14)
        f.pack(side="left", expand=True, fill="both", padx=5)
        if icon:
            tk.Label(f, text=icon, font=("Segoe UI", 16),
                     fg=color or T["ACCENT"], bg=T["BG2"]).pack(anchor="w")
        tk.Label(f, text=title, font=("Segoe UI", 9),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(2,0))
        tk.Label(f, text=value, font=("Segoe UI", 20, "bold"),
                 fg=color or T["TEXT"], bg=T["BG2"]).pack(anchor="w")

    def _badge(self, parent, text, color):
        T = self.T
        tk.Label(parent, text=f"  {text}  ",
                 font=("Segoe UI", 8, "bold"),
                 fg=color, bg=T["BG"],
                 highlightthickness=1, highlightbackground=color,
                 padx=2, pady=1).pack(side="left", padx=4)

    def _treeview(self, parent, cols, heights=14):
        T = self.T
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("S.Treeview",
            background=T["BG2"], foreground=T["TEXT"],
            rowheight=28, fieldbackground=T["BG2"],
            font=("Segoe UI", 10))
        style.configure("S.Treeview.Heading",
            background=T["BG3"], foreground=T["TEXT2"],
            font=("Segoe UI", 9, "bold"), relief="flat")
        style.map("S.Treeview",
            background=[("selected", T["SEL_BG"])],
            foreground=[("selected", T["ACCENT"])])
        fr  = tk.Frame(parent, bg=T["BG"])
        fr.pack(fill="both", expand=True, pady=6)
        tv  = ttk.Treeview(fr, columns=cols, show="headings",
                            style="S.Treeview", height=heights)
        vsb = ttk.Scrollbar(fr, orient="vertical", command=tv.yview)
        hsb = ttk.Scrollbar(fr, orient="horizontal", command=tv.xview)
        tv.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        tv.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")
        hsb.pack(side="bottom", fill="x")
        return tv

    def _progress_bar(self, parent, pct, color=None, height=6, width=None):
        T = self.T
        color = color or T["ACCENT"]
        bar_bg = tk.Frame(parent, bg=T["BG3"], height=height)
        if width:
            bar_bg.config(width=width)
            bar_bg.pack_propagate(False)
        bar_bg.pack(fill="x" if not width else None, anchor="w", pady=2)
        tk.Frame(bar_bg, bg=color, height=height,
                 width=int((width or 400) * pct)).place(x=0, y=0)
        return bar_bg

    def _draw_bar_chart(self, parent, data: dict, title="", color=None, width=580, height=180):
        T = self.T
        color = color or T["ACCENT"]
        cv = tk.Canvas(parent, width=width, height=height,
                       bg=T["BG2"], highlightthickness=0)
        cv.pack(anchor="w", pady=4, padx=4)
        if not data: return
        max_v = max(data.values()) or 1
        n     = len(data)
        pad   = 36
        bar_w = max(12, (width - pad*2) // n - 8)
        for i, (lbl, val) in enumerate(data.items()):
            x0    = pad + i * ((width - pad*2) // n)
            bar_h = int((height - 48) * val / max_v)
            y0    = height - 28 - bar_h
            cv.create_rectangle(x0+2, y0+4, x0+bar_w+2, height-26,
                                 fill=T["BG4"], outline="")
            cv.create_rectangle(x0, y0, x0+bar_w, height-28,
                                 fill=color, outline="")
            cv.create_text(x0+bar_w//2, height-14, text=str(lbl),
                           fill=T["TEXT2"], font=("Segoe UI", 7))
            cv.create_text(x0+bar_w//2, y0-10, text=str(round(val, 1)),
                           fill=T["TEXT"], font=("Segoe UI", 8, "bold"))

    def _draw_pie(self, parent, data: dict, width=260, height=240):
        T = self.T
        COLORS = [T["GREEN"], T["ACCENT"], T["PURPLE"], T["YELLOW"], T["RED"]]
        cv = tk.Canvas(parent, width=width, height=height,
                       bg=T["BG2"], highlightthickness=0)
        cv.pack(anchor="w", pady=4, padx=4)
        total = sum(data.values()) or 1
        start = 90
        cx, cy, r = 90, height//2, 70
        for i, (lbl, val) in enumerate(data.items()):
            if val == 0: continue
            extent = 360 * val / total
            col    = COLORS[i % len(COLORS)]
            cv.create_arc(cx-r, cy-r, cx+r, cy+r,
                          start=start, extent=extent,
                          fill=col, outline=T["BG2"], width=2)
            ly = 20 + i * 22
            cv.create_rectangle(width-90, ly, width-78, ly+10, fill=col, outline="")
            cv.create_text(width-74, ly+5,
                           text=f"{lbl}  {val}", anchor="w",
                           fill=T["TEXT2"], font=("Segoe UI", 8))
            start += extent

    # ── DASHBOARD ──────────────────────────────────────────────
    def _page_dashboard(self):
        T  = self.T
        outer = self._scrollable()

        roster = self.roster
        n      = len(roster)
        passes = sum(1 for s in roster if s["grade"] != "Fail")
        avgs   = [s["average"] for s in roster]
        aplus  = sum(1 for s in roster if s["grade"] == "A+")
        low    = sum(1 for s in roster if s["attendance"] < 60 or s["average"] < 50)

        sr = tk.Frame(outer, bg=T["BG"]); sr.pack(fill="x", padx=24, pady=(20, 8))
        icons = ["👥", "✅", "📊", "⭐", "⚠"]
        vals  = [
            str(n),
            f"{passes/n*100:.0f}%" if n else "—",
            f"{max(avgs):.1f}" if avgs else "—",
            str(aplus),
            str(low),
        ]
        titles = ["Total Students", "Pass Rate", "Highest Avg", "A+ Students", "Need Attention"]
        colors = [T["TEXT"], T["GREEN"], T["ACCENT"], T["YELLOW"], T["RED"]]
        for i in range(5):
            self._stat_card(sr, titles[i], vals[i], colors[i], icons[i])

        if not roster:
            f = self._card(outer, padx=40, pady=40)
            f.pack(fill="x", padx=24, pady=20)
            tk.Label(f, text="No students yet", font=("Segoe UI", 14, "bold"),
                     fg=T["TEXT2"], bg=T["BG2"]).pack()
            tk.Label(f, text="Go to ➕ Add Student in the sidebar to get started.",
                     font=("Segoe UI", 10), fg=T["TEXT2"], bg=T["BG2"]).pack(pady=4)
            return

        charts_row = tk.Frame(outer, bg=T["BG"]); charts_row.pack(fill="x", padx=24, pady=8)

        pie_card = self._card(charts_row, padx=16, pady=16)
        pie_card.pack(side="left", fill="both", padx=(0, 8))
        tk.Label(pie_card, text="Grade Distribution", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT"], bg=T["BG2"]).pack(anchor="w", pady=(0, 6))
        gcounts = {g: sum(1 for s in roster if s["grade"] == g)
                   for g in ["A+","A","B","C","Fail"]
                   if any(s["grade"] == g for s in roster)}
        self._draw_pie(pie_card, gcounts)

        bar_card = self._card(charts_row, padx=16, pady=16)
        bar_card.pack(side="left", fill="both", expand=True, padx=(8, 0))
        tk.Label(bar_card, text="Subject Averages", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT"], bg=T["BG2"]).pack(anchor="w", pady=(0, 6))
        sub_avgs = {}
        for i in range(len(self.subjects)):
            code = self.subject_codes[i] if i < len(self.subject_codes) else self.subjects[i][:3]
            sub_avgs[code] = round(np.mean([r["marks"][i] for r in roster]), 1)
        self._draw_bar_chart(bar_card, sub_avgs, color=T["ACCENT2"], width=520)

        self._section_label(outer, "ML Model Diagnostics")
        mr = tk.Frame(outer, bg=T["BG"]); mr.pack(fill="x", padx=24, pady=(0, 8))
        ml_icons = {"Accuracy":"🎯","Precision":"🔬","Recall":"📡","F1 Score":"⚖"}
        for k, v in ML_METRICS.items():
            self._stat_card(mr, k, f"{v:.1%}", T["ACCENT"], ml_icons.get(k,""))

        low_list = [s for s in roster if s["attendance"] < 60 or s["average"] < 50 or s["ml_pred"] == "FAIL"]
        if low_list:
            self._section_label(outer, "⚠  Students Needing Attention")
            for s in low_list:
                f = self._card(outer, padx=18, pady=12, bg=T["BG2"])
                f.pack(fill="x", padx=24, pady=3)
                top = tk.Frame(f, bg=T["BG2"]); top.pack(fill="x")
                tk.Label(top, text=f"{s['name']}", font=("Segoe UI", 11, "bold"),
                         fg=T["TEXT"], bg=T["BG2"]).pack(side="left")
                tk.Label(top, text=f"  {s['roll']}", font=("Segoe UI", 10),
                         fg=T["TEXT2"], bg=T["BG2"]).pack(side="left")
                reasons = []
                if s["attendance"] < 60:   reasons.append("Low attendance")
                if s["average"]    < 50:   reasons.append("Low average")
                if s["ml_pred"] == "FAIL": reasons.append("ML → FAIL")
                tags = tk.Frame(f, bg=T["BG2"]); tags.pack(anchor="w", pady=4)
                for r in reasons:
                    self._badge(tags, r, T["RED"])

    # ── ADD STUDENT ────────────────────────────────────────────
    def _page_add(self):
        T = self.T
        outer = self._scrollable()

        self.v_name = tk.StringVar()
        self.v_roll = tk.StringVar()
        self.v_marks = [tk.IntVar(value=70) for _ in self.subjects]
        self.v_att   = tk.IntVar(value=80)
        self.v_hrs   = tk.DoubleVar(value=2.5)
        self.v_asgn  = tk.IntVar(value=70)
        self.v_prev  = tk.IntVar(value=65)

        id_card = self._card(outer, padx=24, pady=20)
        id_card.pack(fill="x", padx=24, pady=(20, 8))
        tk.Label(id_card, text="Student Identity", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 10))
        r1 = tk.Frame(id_card, bg=T["BG2"]); r1.pack(fill="x")
        for lbl, var, w in [("Full Name *", self.v_name, 32), ("Roll Number *", self.v_roll, 18)]:
            f = tk.Frame(r1, bg=T["BG2"]); f.pack(side="left", padx=(0, 20))
            tk.Label(f, text=lbl, font=("Segoe UI", 9), fg=T["TEXT2"],
                     bg=T["BG2"]).pack(anchor="w", pady=(0, 3))
            self._entry(f, var, w).pack(anchor="w")

        marks_card = self._card(outer, padx=24, pady=20)
        marks_card.pack(fill="x", padx=24, pady=8)
        tk.Label(marks_card, text="Subject Marks", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 10))
        self.marks_grid = tk.Frame(marks_card, bg=T["BG2"])
        self.marks_grid.pack(fill="x")
        self._render_marks_spinners(self.marks_grid, self.v_marks)

        met_card = self._card(outer, padx=24, pady=20)
        met_card.pack(fill="x", padx=24, pady=8)
        tk.Label(met_card, text="Performance Metrics", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 10))
        r3 = tk.Frame(met_card, bg=T["BG2"]); r3.pack(fill="x")
        for lbl, var, lo, hi, hint in [
            ("Attendance %",   self.v_att,  0,   100,  ">=75% recommended"),
            ("Study Hrs/Day",  self.v_hrs,  0.0, 10.0, ">=2h recommended"),
            ("Assignment %",   self.v_asgn, 0,   100,  "completion rate"),
            ("Prev Marks %",   self.v_prev, 0,   100,  "last exam score"),
        ]:
            f = tk.Frame(r3, bg=T["BG2"]); f.pack(side="left", padx=(0, 20))
            tk.Label(f, text=lbl, font=("Segoe UI", 9), fg=T["TEXT2"],
                     bg=T["BG2"]).pack(anchor="w", pady=(0, 3))
            self._spin(f, var, lo, hi).pack(anchor="w")
            tk.Label(f, text=hint, font=("Segoe UI", 7),
                     fg=T["TEXT3"], bg=T["BG2"]).pack(anchor="w", pady=(2, 0))

        sub_frame = tk.Frame(outer, bg=T["BG"]); sub_frame.pack(fill="x", padx=24, pady=(4, 16))
        self._btn(sub_frame, "  Add Student  ", self._add_student,
                  color=T["ACCENT2"]).pack(side="left")
        self._ghost_btn(sub_frame, "Clear", self._clear_add_form).pack(side="left", padx=8)

        self.add_result = tk.Frame(outer, bg=T["BG"])
        self.add_result.pack(fill="x", padx=24, pady=4)

    def _render_marks_spinners(self, parent, vars_list):
        T = self.T
        for w in parent.winfo_children():
            w.destroy()
        for i, sub in enumerate(self.subjects):
            f = tk.Frame(parent, bg=T["BG2"]); f.pack(side="left", padx=(0, 16))
            tk.Label(f, text=self._subject_label(i), font=("Segoe UI", 9),
                     fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 3))
            self._spin(f, vars_list[i], 0, MAX_MARK).pack(anchor="w")

    def _clear_add_form(self):
        self.v_name.set(""); self.v_roll.set("")
        for v in self.v_marks: v.set(70)
        self.v_att.set(80); self.v_hrs.set(2.5)
        self.v_asgn.set(70); self.v_prev.set(65)

    def _add_student(self):
        T    = self.T
        name = self.v_name.get().strip()
        roll = self.v_roll.get().strip()
        if not name or not roll:
            messagebox.showerror("Missing Fields", "Name and Roll Number are required."); return
        if any(s["roll"] == roll for s in self.roster):
            messagebox.showerror("Duplicate Roll", f"Roll number {roll} already exists."); return

        marks  = [v.get() for v in self.v_marks]
        total  = sum(marks)
        avg    = total / len(marks)
        grade  = calc_grade(avg)
        att    = self.v_att.get()
        hrs    = self.v_hrs.get()
        asgn   = self.v_asgn.get()
        prev   = self.v_prev.get()
        ml_res, pass_p, fail_p = ml_predict(att, hrs, prev, asgn)
        today  = datetime.date.today().isoformat()

        student = dict(
            name=name, roll=roll, marks=marks, total=total, average=avg,
            grade=grade, attendance=att, study_hours=hrs,
            assignment=asgn, prev_marks=prev,
            ml_pred=ml_res, pass_prob=pass_p, added=today
        )
        self.roster.append(student)
        self.attendance_data[roll] = {}
        if roll not in self.progress:
            self.progress[roll] = []
        self.progress[roll].append({"date": today, "avg": avg, "grade": grade})

        for w in self.add_result.winfo_children(): w.destroy()
        res = self._card(self.add_result, padx=24, pady=20)
        res.pack(fill="x")

        color = T["GREEN"] if ml_res == "PASS" else T["RED"]
        top = tk.Frame(res, bg=T["BG2"]); top.pack(fill="x")
        tk.Label(top, text="✓  Student added successfully",
                 font=("Segoe UI", 12, "bold"), fg=T["GREEN"], bg=T["BG2"]).pack(side="left")
        tk.Label(top, text=f"  {name}  ({roll})",
                 font=("Segoe UI", 11), fg=T["TEXT2"], bg=T["BG2"]).pack(side="left")

        sr = tk.Frame(res, bg=T["BG2"]); sr.pack(fill="x", pady=(12, 8))
        for t, v, c in [
            ("Total",      f"{total}/{MAX_MARK*len(self.subjects)}", T["TEXT"]),
            ("Average",    f"{avg:.1f}%",                            T["TEXT"]),
            ("Grade",      grade,                                     grade_color(grade, T)),
            ("ML Result",  ml_res,                                    color),
            ("Pass Prob",  f"{pass_p*100:.1f}%",                     T["GREEN"]),
        ]:
            f = tk.Frame(sr, bg=T["BG3"], padx=14, pady=10,
                         highlightthickness=1, highlightbackground=T["BORDER"])
            f.pack(side="left", padx=(0, 6))
            tk.Label(f, text=t, font=("Segoe UI", 8), fg=T["TEXT2"], bg=T["BG3"]).pack(anchor="w")
            tk.Label(f, text=v, font=("Segoe UI", 14, "bold"), fg=c, bg=T["BG3"]).pack(anchor="w")

        pb_bg = tk.Frame(res, bg=T["BG3"], height=8)
        pb_bg.pack(fill="x", pady=(0, 8))
        pb_bg.pack_propagate(False)
        tk.Frame(pb_bg, bg=color, height=8).place(x=0, y=0, relwidth=pass_p)

        tips = get_tips(att, hrs, prev, asgn)
        if tips:
            tips_f = tk.Frame(res, bg=T["BG3"], padx=14, pady=12,
                              highlightthickness=1, highlightbackground=T["BORDER"])
            tips_f.pack(fill="x")
            tk.Label(tips_f, text="Suggestions", font=("Segoe UI", 9, "bold"),
                     fg=T["YELLOW"], bg=T["BG3"]).pack(anchor="w", pady=(0, 4))
            for tip in tips:
                tk.Label(tips_f, text=f">  {tip}", font=("Segoe UI", 9),
                         fg=T["TEXT2"], bg=T["BG3"]).pack(anchor="w")
        else:
            tk.Label(res, text="Excellent profile — keep it up!",
                     font=("Segoe UI", 10, "bold"), fg=T["GREEN"],
                     bg=T["BG2"]).pack(anchor="w", pady=4)

        self.v_name.set(""); self.v_roll.set("")
        self._update_alerts()

        if messagebox.askyesno("Export Report Card", f"Export {name}'s report card as a text file?"):
            self._export_pdf_single(student)

    # ── EDIT STUDENT ───────────────────────────────────────────
    def _page_edit(self):
        T = self.T
        outer = self._scrollable()

        if not self.roster:
            f = self._card(outer, padx=40, pady=40)
            f.pack(fill="x", padx=24, pady=40)
            tk.Label(f, text="No students to edit", font=("Segoe UI", 13, "bold"),
                     fg=T["TEXT2"], bg=T["BG2"]).pack()
            return

        sel_card = self._card(outer, padx=20, pady=16)
        sel_card.pack(fill="x", padx=24, pady=(20, 8))
        tk.Label(sel_card, text="Select Student", font=("Segoe UI", 9),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 6))

        row = tk.Frame(sel_card, bg=T["BG2"]); row.pack(fill="x")
        self.edit_var = tk.StringVar()
        names = [f"{s['name']}  —  {s['roll']}" for s in self.roster]
        cb = ttk.Combobox(row, textvariable=self.edit_var,
                          values=names, state="readonly", width=36)
        cb.pack(side="left", padx=(0, 10))
        self._btn(row, "Load", lambda: self._load_edit(), color=T["ACCENT"], small=True).pack(side="left")

        self.edit_form_frame = tk.Frame(outer, bg=T["BG"])
        self.edit_form_frame.pack(fill="x", padx=24, pady=4)

    def _load_edit(self):
        T   = self.T
        sel = self.edit_var.get()
        if not sel: return
        roll = sel.split("—")[-1].strip()
        s    = next((x for x in self.roster if x["roll"] == roll), None)
        if not s: return

        for w in self.edit_form_frame.winfo_children(): w.destroy()

        self.ev_name  = tk.StringVar(value=s["name"])
        self.ev_marks = [tk.IntVar(value=m) for m in s["marks"]]
        while len(self.ev_marks) < len(self.subjects):
            self.ev_marks.append(tk.IntVar(value=70))
        self.ev_att   = tk.IntVar(value=s["attendance"])
        self.ev_hrs   = tk.DoubleVar(value=s["study_hours"])
        self.ev_asgn  = tk.IntVar(value=s["assignment"])
        self.ev_prev  = tk.IntVar(value=s["prev_marks"])
        self._edit_roll = roll

        nc = self._card(self.edit_form_frame, padx=20, pady=16)
        nc.pack(fill="x", pady=(12, 6))
        tk.Label(nc, text="Name", font=("Segoe UI", 9), fg=T["TEXT2"],
                 bg=T["BG2"]).pack(anchor="w", pady=(0, 4))
        r = tk.Frame(nc, bg=T["BG2"]); r.pack(fill="x")
        self._entry(r, self.ev_name, 34).pack(side="left")
        tk.Label(r, text=f"  Roll: {roll}", font=("Segoe UI", 10),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(side="left", padx=12)

        mc = self._card(self.edit_form_frame, padx=20, pady=16)
        mc.pack(fill="x", pady=6)
        tk.Label(mc, text="Subject Marks", font=("Segoe UI", 9), fg=T["TEXT2"],
                 bg=T["BG2"]).pack(anchor="w", pady=(0, 8))
        mg = tk.Frame(mc, bg=T["BG2"]); mg.pack(fill="x")
        self._render_marks_spinners(mg, self.ev_marks)

        xc = self._card(self.edit_form_frame, padx=20, pady=16)
        xc.pack(fill="x", pady=6)
        tk.Label(xc, text="Performance Metrics", font=("Segoe UI", 9), fg=T["TEXT2"],
                 bg=T["BG2"]).pack(anchor="w", pady=(0, 8))
        r3 = tk.Frame(xc, bg=T["BG2"]); r3.pack(fill="x")
        for lbl, var, lo, hi in [
            ("Attendance %",  self.ev_att, 0, 100),
            ("Study Hrs/Day", self.ev_hrs, 0.0, 10.0),
            ("Assignment %",  self.ev_asgn, 0, 100),
            ("Prev Marks %",  self.ev_prev, 0, 100),
        ]:
            f = tk.Frame(r3, bg=T["BG2"]); f.pack(side="left", padx=(0, 16))
            tk.Label(f, text=lbl, font=("Segoe UI", 9), fg=T["TEXT2"],
                     bg=T["BG2"]).pack(anchor="w", pady=(0, 4))
            self._spin(f, var, lo, hi).pack(anchor="w")

        bf = tk.Frame(self.edit_form_frame, bg=T["BG"]); bf.pack(fill="x", pady=10)
        self._btn(bf, "  Save Changes  ", self._save_edit, color=T["ACCENT2"]).pack(side="left")
        self._btn(bf, "  Delete  ", lambda: self._delete_student(roll),
                  color=T["RED"]).pack(side="left", padx=8)

    def _save_edit(self):
        roll = self._edit_roll
        idx  = next((i for i, s in enumerate(self.roster) if s["roll"] == roll), None)
        if idx is None: return
        marks = [v.get() for v in self.ev_marks]
        total = sum(marks); avg = total / len(marks); grade = calc_grade(avg)
        att   = self.ev_att.get(); hrs = self.ev_hrs.get()
        asgn  = self.ev_asgn.get(); prev = self.ev_prev.get()
        ml_res, pass_p, _ = ml_predict(att, hrs, prev, asgn)
        self.roster[idx].update(dict(
            name=self.ev_name.get().strip(), marks=marks,
            total=total, average=avg, grade=grade,
            attendance=att, study_hours=hrs,
            assignment=asgn, prev_marks=prev,
            ml_pred=ml_res, pass_prob=pass_p
        ))
        today = datetime.date.today().isoformat()
        if roll not in self.progress: self.progress[roll] = []
        self.progress[roll].append({"date": today, "avg": avg, "grade": grade})
        messagebox.showinfo("Saved", "Student record updated.")
        self._update_alerts()
        self._switch("📝  Edit Student")

    def _delete_student(self, roll):
        if messagebox.askyesno("Delete Student", f"Permanently delete student {roll}?"):
            self.roster = [s for s in self.roster if s["roll"] != roll]
            self.progress.pop(roll, None)
            self.attendance_data.pop(roll, None)
            self._update_alerts()
            self._switch("📝  Edit Student")

    # ── ROSTER ─────────────────────────────────────────────────
    def _page_roster(self):
        T = self.T
        outer = tk.Frame(self.content, bg=T["BG"])
        outer.pack(fill="both", expand=True, padx=24, pady=16)

        sf = tk.Frame(outer, bg=T["BG"]); sf.pack(fill="x", pady=(0, 10))
        tk.Label(sf, text="🔍", font=("Segoe UI", 11), fg=T["TEXT2"],
                 bg=T["BG"]).pack(side="left")
        self.v_search  = tk.StringVar()
        self.v_gfilter = tk.StringVar(value="All Grades")
        self.v_search.trace_add("write",  lambda *_: self._refresh_roster())
        self.v_gfilter.trace_add("write", lambda *_: self._refresh_roster())
        self._entry(sf, self.v_search, 26).pack(side="left", padx=(4, 10))
        ttk.Combobox(sf, textvariable=self.v_gfilter,
                     values=["All Grades","A+","A","B","C","Fail"],
                     state="readonly", width=12).pack(side="left")
        self._ghost_btn(sf, "Export CSV", self._export_roster_csv).pack(side="right")
        self._ghost_btn(sf, "Export Report", self._export_roster_pdf).pack(side="right", padx=6)

        cols = ("Name","Roll") + tuple(self.subjects) + ("Total","Avg","Grade","ML","Pass%","Att%")
        self.roster_tree = self._treeview(outer, cols, heights=18)
        widths = [140, 85] + [70]*len(self.subjects) + [65, 65, 60, 65, 58, 58]
        for idx, (c, w) in enumerate(zip(cols, widths)):
            heading = self._subject_label(idx - 2) if 2 <= idx < 2 + len(self.subjects) else c
            self.roster_tree.heading(c, text=heading)
            self.roster_tree.column(c, width=w, anchor="center")
        self._refresh_roster()

    def _refresh_roster(self):
        if not hasattr(self, "roster_tree"): return
        self.roster_tree.delete(*self.roster_tree.get_children())
        srch = self.v_search.get().lower()  if hasattr(self, "v_search")  else ""
        gf   = self.v_gfilter.get()         if hasattr(self, "v_gfilter") else "All Grades"
        for s in self.roster:
            if srch and srch not in s["name"].lower() and srch not in s["roll"].lower(): continue
            if gf not in ("All Grades", "All") and s["grade"] != gf: continue
            marks = list(s["marks"]) + ["-"] * (len(self.subjects) - len(s["marks"]))
            self.roster_tree.insert("", "end", iid=s["roll"], values=(
                s["name"], s["roll"], *marks,
                s["total"], f"{s['average']:.1f}",
                s["grade"], s["ml_pred"],
                f"{s['pass_prob']*100:.1f}%",
                f"{s['attendance']}%"
            ))

    def _export_roster_csv(self):
        if not self.roster:
            messagebox.showinfo("Empty", "No students to export."); return
        path = filedialog.asksaveasfilename(defaultextension=".csv",
            filetypes=[("CSV","*.csv")], initialfile="student_roster.csv")
        if not path: return
        rows = []
        for s in self.roster:
            row = {"Name": s["name"], "Roll": s["roll"]}
            for i, sub in enumerate(self.subjects):
                row[self._subject_label(i)] = s["marks"][i] if i < len(s["marks"]) else "-"
            row.update({"Total": s["total"], "Average": round(s["average"],1),
                        "Grade": s["grade"], "ML": s["ml_pred"],
                        "Pass%": f"{s['pass_prob']*100:.1f}%",
                        "Attendance": f"{s['attendance']}%"})
            rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        messagebox.showinfo("Exported", f"Saved to:\n{path}")

    def _export_roster_pdf(self):
        if not self.roster:
            messagebox.showinfo("Empty", "No students to export."); return
        path = filedialog.asksaveasfilename(defaultextension=".txt",
            filetypes=[("Text Report","*.txt")], initialfile="roster_report.txt")
        if not path: return
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
        lines = ["=" * 72,
                 "           STUDENT PERFORMANCE DETECTOR — ROSTER REPORT",
                 f"           Generated: {now}",
                 "=" * 72, ""]
        for s in self.roster:
            lines += [
                f"  Name    : {s['name']}   Roll: {s['roll']}",
                f"  Marks   : " + "  ".join(f"{self._subject_label(i)}={s['marks'][i] if i < len(s['marks']) else '-'}"
                                             for i in range(len(self.subjects))),
                f"  Total   : {s['total']}   Average: {s['average']:.1f}%   Grade: {s['grade']}",
                f"  ML      : {s['ml_pred']}  ({s['pass_prob']*100:.1f}% pass probability)",
                f"  Attend  : {s['attendance']}%   Study: {s['study_hours']}h/day",
                "  " + "-" * 68, ""
            ]
        with open(path, "w") as f:
            f.write("\n".join(lines))
        messagebox.showinfo("Exported", f"Report saved to:\n{path}")

    def _export_pdf_single(self, s):
        path = filedialog.asksaveasfilename(defaultextension=".txt",
            filetypes=[("Text Report","*.txt")],
            initialfile=f"report_{s['roll']}.txt")
        if not path: return
        lines = [
            "=" * 52,
            "          STUDENT REPORT CARD",
            f"          {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "=" * 52,
            f"  Name      : {s['name']}",
            f"  Roll No   : {s['roll']}",
            "", "  — MARKS —",
        ]
        for i in range(len(self.subjects)):
            m = s["marks"][i] if i < len(s["marks"]) else "-"
            lines.append(f"  {self._subject_label(i):<22}: {m}")
        lines += [
            "",
            f"  Total     : {s['total']} / {MAX_MARK * len(self.subjects)}",
            f"  Average   : {s['average']:.1f}%",
            f"  Grade     : {s['grade']}",
            "", "  — ML PREDICTION —",
            f"  Result    : {s['ml_pred']}",
            f"  Pass Prob : {s['pass_prob']*100:.1f}%",
            "", "  — METRICS —",
            f"  Attendance  : {s['attendance']}%",
            f"  Study Hours : {s['study_hours']}h/day",
            f"  Assignment  : {s['assignment']}%",
            f"  Prev Marks  : {s['prev_marks']}%",
            "", "  — SUGGESTIONS —",
        ]
        tips = get_tips(s["attendance"], s["study_hours"], s["prev_marks"], s["assignment"])
        lines += [f"  > {t}" for t in tips] if tips else ["  All metrics look great!"]
        lines += ["", "=" * 52]
        with open(path, "w") as f:
            f.write("\n".join(lines))
        messagebox.showinfo("Report Card Saved", f"Saved to:\n{path}")

    # ── LEADERBOARD ────────────────────────────────────────────
    def _page_leaderboard(self):
        T = self.T
        outer = self._scrollable()

        if not self.roster:
            f = self._card(outer, padx=40, pady=40)
            f.pack(fill="x", padx=24, pady=40)
            tk.Label(f, text="No students yet", font=("Segoe UI", 13, "bold"),
                     fg=T["TEXT2"], bg=T["BG2"]).pack()
            return

        sorted_r = sorted(self.roster, key=lambda s: s["average"], reverse=True)
        medals = ["🥇","🥈","🥉"]

        tk.Label(outer, text="", bg=T["BG"]).pack(pady=8)
        for rank, s in enumerate(sorted_r, 1):
            f = self._card(outer, padx=20, pady=14)
            f.pack(fill="x", padx=24, pady=3)
            gc    = grade_color(s["grade"], T)
            medal = medals[rank-1] if rank <= 3 else f"#{rank}"

            tk.Label(f, text=medal, font=("Segoe UI", 14, "bold"),
                     fg=T["YELLOW"], bg=T["BG2"], width=4).pack(side="left")

            nf = tk.Frame(f, bg=T["BG2"]); nf.pack(side="left")
            tk.Label(nf, text=s["name"], font=("Segoe UI", 11, "bold"),
                     fg=T["TEXT"], bg=T["BG2"]).pack(anchor="w")
            tk.Label(nf, text=s["roll"], font=("Segoe UI", 9),
                     fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w")

            for lbl, val, col in [
                (f"{s['average']:.1f}%", "avg", gc),
                (s["grade"], "grade", gc),
                (s["ml_pred"], "ml", T["GREEN"] if s["ml_pred"]=="PASS" else T["RED"]),
            ]:
                sf2 = tk.Frame(f, bg=T["BG3"], padx=10, pady=6)
                sf2.pack(side="left", padx=(12,0))
                tk.Label(sf2, text=lbl, font=("Segoe UI", 13, "bold"), fg=col, bg=T["BG3"]).pack()
                tk.Label(sf2, text=val, font=("Segoe UI", 7), fg=T["TEXT2"], bg=T["BG3"]).pack()

            bar_w = 220
            bar_bg = tk.Frame(f, bg=T["BG3"], height=6, width=bar_w)
            bar_bg.pack(side="right", padx=16)
            bar_bg.pack_propagate(False)
            tk.Frame(bar_bg, bg=gc, height=6,
                     width=int(bar_w * s["average"] / 100)).place(x=0, y=0)
            tk.Label(f, text=f"  {s['attendance']}% att", font=("Segoe UI", 8),
                     fg=T["TEXT2"], bg=T["BG2"]).pack(side="right")

        self._section_label(outer, "Subject Toppers")
        tr = tk.Frame(outer, bg=T["BG"]); tr.pack(fill="x", padx=24, pady=(0, 20))
        for i in range(len(self.subjects)):
            students_with_mark = [s for s in self.roster if i < len(s["marks"])]
            if not students_with_mark: continue
            best = max(students_with_mark, key=lambda s: s["marks"][i])
            f = tk.Frame(tr, bg=T["BG2"],
                highlightthickness=1, highlightbackground=T["BORDER"],
                padx=16, pady=12)
            f.pack(side="left", expand=True, fill="both", padx=(0, 6))
            tk.Label(f, text=self._subject_label(i), font=("Segoe UI", 8),
                     fg=T["TEXT3"], bg=T["BG2"]).pack(anchor="w")
            tk.Label(f, text=best["name"], font=("Segoe UI", 10, "bold"),
                     fg=T["TEXT"], bg=T["BG2"]).pack(anchor="w")
            tk.Label(f, text=f"{best['marks'][i]} / {MAX_MARK}",
                     font=("Segoe UI", 15, "bold"),
                     fg=T["ACCENT2"], bg=T["BG2"]).pack(anchor="w")

    # ── ML PREDICTOR ───────────────────────────────────────────
    def _page_ml(self):
        T = self.T
        outer = self._scrollable()
        tk.Label(outer, text="", bg=T["BG"]).pack(pady=8)

        input_card = self._card(outer, padx=24, pady=20)
        input_card.pack(fill="x", padx=24, pady=(0, 8))
        tk.Label(input_card, text="Input Features", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 12))

        self.ml_att  = tk.IntVar(value=75)
        self.ml_hrs  = tk.DoubleVar(value=2.0)
        self.ml_mrk  = tk.IntVar(value=60)
        self.ml_asgn = tk.IntVar(value=65)

        r = tk.Frame(input_card, bg=T["BG2"]); r.pack(fill="x")
        for lbl, var, lo, hi, hint in [
            ("Attendance %",   self.ml_att,  0,   100,  "class presence"),
            ("Study Hrs/Day",  self.ml_hrs,  0.0, 10.0, "self-study daily"),
            ("Previous Marks", self.ml_mrk,  0,   100,  "last exam %"),
            ("Assignment %",   self.ml_asgn, 0,   100,  "completion rate"),
        ]:
            f = tk.Frame(r, bg=T["BG2"]); f.pack(side="left", padx=(0, 20))
            tk.Label(f, text=lbl, font=("Segoe UI", 9), fg=T["TEXT2"],
                     bg=T["BG2"]).pack(anchor="w", pady=(0, 3))
            self._spin(f, var, lo, hi).pack(anchor="w")
            tk.Label(f, text=hint, font=("Segoe UI", 7), fg=T["TEXT3"],
                     bg=T["BG2"]).pack(anchor="w", pady=(2, 0))

        self.ml_res_frame = tk.Frame(outer, bg=T["BG"])
        self.ml_res_frame.pack(fill="x", padx=24, pady=4)

        self._btn(input_card, "  Run Prediction  ", self._run_ml,
                  color=T["ACCENT"]).pack(pady=(14, 0), anchor="w")

        diag = self._card(outer, padx=20, pady=16)
        diag.pack(fill="x", padx=24, pady=8)
        tk.Label(diag, text="Model Performance", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 10))
        dr = tk.Frame(diag, bg=T["BG2"]); dr.pack(fill="x")
        for k, v in ML_METRICS.items():
            f = tk.Frame(dr, bg=T["BG3"], padx=14, pady=10,
                         highlightthickness=1, highlightbackground=T["BORDER"])
            f.pack(side="left", padx=(0, 6))
            tk.Label(f, text=k, font=("Segoe UI", 8), fg=T["TEXT2"], bg=T["BG3"]).pack(anchor="w")
            tk.Label(f, text=f"{v:.1%}", font=("Segoe UI", 16, "bold"),
                     fg=T["ACCENT2"], bg=T["BG3"]).pack(anchor="w")
            bar = tk.Frame(f, bg=T["BG4"], height=3, width=80)
            bar.pack(anchor="w", pady=(3, 0)); bar.pack_propagate(False)
            tk.Frame(bar, bg=T["ACCENT2"], height=3, width=int(80*v)).place(x=0, y=0)

    def _run_ml(self):
        T    = self.T
        att  = self.ml_att.get(); hrs  = self.ml_hrs.get()
        mrk  = self.ml_mrk.get(); asgn = self.ml_asgn.get()
        res, pass_p, fail_p = ml_predict(att, hrs, mrk, asgn)

        for w in self.ml_res_frame.winfo_children(): w.destroy()
        c = self._card(self.ml_res_frame, padx=24, pady=18); c.pack(fill="x")

        color = T["GREEN"] if res == "PASS" else T["RED"]
        top = tk.Frame(c, bg=T["BG2"]); top.pack(fill="x")
        tk.Label(top, text="PASS" if res == "PASS" else "FAIL",
                 font=("Segoe UI", 28, "bold"), fg=color, bg=T["BG2"]).pack(side="left")
        tk.Label(top, text="  Prediction result",
                 font=("Segoe UI", 10), fg=T["TEXT2"], bg=T["BG2"]).pack(side="left", pady=(12,0))

        sr = tk.Frame(c, bg=T["BG2"]); sr.pack(fill="x", pady=10)
        for t, v, col in [("Pass Probability", f"{pass_p*100:.1f}%", T["GREEN"]),
                           ("Fail Probability", f"{fail_p*100:.1f}%", T["RED"])]:
            f = tk.Frame(sr, bg=T["BG3"], padx=16, pady=12,
                         highlightthickness=1, highlightbackground=T["BORDER"])
            f.pack(side="left", padx=(0, 8))
            tk.Label(f, text=t, font=("Segoe UI", 8), fg=T["TEXT2"], bg=T["BG3"]).pack(anchor="w")
            tk.Label(f, text=v, font=("Segoe UI", 16, "bold"), fg=col, bg=T["BG3"]).pack(anchor="w")

        pb_bg = tk.Frame(c, bg=T["BG3"], height=8)
        pb_bg.pack(fill="x", pady=(0, 10))
        pb_bg.pack_propagate(False)
        tk.Frame(pb_bg, bg=color, height=8).place(x=0, y=0, relwidth=pass_p)

        tips = get_tips(att, hrs, mrk, asgn)
        if tips:
            tf = tk.Frame(c, bg=T["BG3"], padx=14, pady=10,
                          highlightthickness=1, highlightbackground=T["BORDER"])
            tf.pack(fill="x")
            tk.Label(tf, text="Suggestions", font=("Segoe UI", 9, "bold"),
                     fg=T["YELLOW"], bg=T["BG3"]).pack(anchor="w", pady=(0, 4))
            for t in tips:
                tk.Label(tf, text=f">  {t}", font=("Segoe UI", 9), fg=T["TEXT2"],
                         bg=T["BG3"]).pack(anchor="w")
        else:
            tk.Label(c, text="Great metrics — high pass confidence",
                     font=("Segoe UI", 10, "bold"), fg=T["GREEN"],
                     bg=T["BG2"]).pack(anchor="w", pady=6)

    # ── PROGRESS ───────────────────────────────────────────────
    def _page_progress(self):
        T = self.T
        outer = self._scrollable()
        tk.Label(outer, text="", bg=T["BG"]).pack(pady=8)

        if not self.roster:
            f = self._card(outer, padx=40, pady=40)
            f.pack(fill="x", padx=24, pady=40)
            tk.Label(f, text="No students yet", font=("Segoe UI", 13, "bold"),
                     fg=T["TEXT2"], bg=T["BG2"]).pack()
            return

        ctrl = self._card(outer, padx=20, pady=16)
        ctrl.pack(fill="x", padx=24, pady=(0, 8))
        tk.Label(ctrl, text="Select Student", font=("Segoe UI", 9),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 6))
        row = tk.Frame(ctrl, bg=T["BG2"]); row.pack(fill="x")
        self.prog_var = tk.StringVar()
        names = [f"{s['name']}  —  {s['roll']}" for s in self.roster]
        ttk.Combobox(row, textvariable=self.prog_var,
                     values=names, state="readonly", width=34).pack(side="left", padx=(0, 10))
        self._btn(row, "Show", self._show_progress, color=T["ACCENT"], small=True).pack(side="left")
        self._btn(row, "+ Snapshot", self._add_snapshot, color=T["ACCENT2"], small=True).pack(side="left", padx=6)

        self.prog_chart_frame = tk.Frame(outer, bg=T["BG"])
        self.prog_chart_frame.pack(fill="x", padx=24, pady=8)

    def _add_snapshot(self):
        sel = self.prog_var.get()
        if not sel: return
        roll = sel.split("—")[-1].strip()
        s    = next((x for x in self.roster if x["roll"] == roll), None)
        if not s: return
        today = datetime.date.today().isoformat()
        if roll not in self.progress: self.progress[roll] = []
        self.progress[roll].append({"date": today, "avg": s["average"], "grade": s["grade"]})
        messagebox.showinfo("Snapshot", f"Progress snapshot saved for {s['name']}.")
        self._show_progress()

    def _show_progress(self):
        T   = self.T
        sel = self.prog_var.get()
        if not sel: return
        roll = sel.split("—")[-1].strip()
        data = self.progress.get(roll, [])
        for w in self.prog_chart_frame.winfo_children(): w.destroy()

        if not data:
            tk.Label(self.prog_chart_frame,
                     text="No snapshots yet — edit marks and click '+ Snapshot'.",
                     font=("Segoe UI", 10), fg=T["TEXT2"], bg=T["BG"]).pack(pady=20)
            return

        W, H = 700, 210
        cv = tk.Canvas(self.prog_chart_frame, width=W, height=H,
                       bg=T["BG2"], highlightthickness=1,
                       highlightbackground=T["BORDER"])
        cv.pack(anchor="w", pady=8)

        avgs  = [d["avg"] for d in data]
        dates = [d["date"] for d in data]
        n     = len(avgs)

        for i in range(5):
            y   = H - int((H-36)*i/4) - 18
            val = i * 25
            cv.create_line(36, y, W-10, y, fill=T["BORDER"], width=1)
            cv.create_text(28, y, text=f"{val}", fill=T["TEXT2"], font=("Segoe UI", 7))

        y50 = H - int((H-36)*0.5) - 18
        cv.create_line(36, y50, W-10, y50, fill=T["LINE_DIM"], dash=(5,3), width=1)
        cv.create_text(W-4, y50, text="50%", fill=T["YELLOW"], font=("Segoe UI", 7), anchor="e")

        if n == 1:
            x = W // 2
            y = H - int((H-36)*avgs[0]/100) - 18
            cv.create_oval(x-7, y-7, x+7, y+7,
                           fill=T["ACCENT"], outline=T["BG2"], width=2)
            cv.create_text(x, y-18, text=f"{avgs[0]:.1f}%",
                           fill=T["TEXT"], font=("Segoe UI", 9, "bold"))
        else:
            pts = []
            for i, avg in enumerate(avgs):
                x = 40 + int((W-60)*i/(n-1))
                y = H - int((H-36)*avg/100) - 18
                pts.append((x, y))
            for i in range(len(pts)-1):
                col = T["ACCENT2"] if avgs[i] >= 50 else T["RED"]
                cv.create_line(pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1],
                               fill=col, width=2, smooth=True)
            for i, (x, y) in enumerate(pts):
                cv.create_oval(x-5, y-5, x+5, y+5,
                               fill=T["ACCENT"], outline=T["BG2"], width=2)
                cv.create_text(x, y-14, text=f"{avgs[i]:.1f}%",
                               fill=T["TEXT"], font=("Segoe UI", 8, "bold"))
                cv.create_text(x, H-6, text=dates[i][-5:],
                               fill=T["TEXT2"], font=("Segoe UI", 7))

        cols = ("Date","Average","Grade")
        tv   = self._treeview(self.prog_chart_frame, cols, heights=min(len(data), 6))
        for c in cols:
            tv.heading(c, text=c); tv.column(c, width=180, anchor="center")
        for d in data:
            tv.insert("", "end", values=(d["date"], f"{d['avg']:.1f}%", d["grade"]))

    # ── ATTENDANCE ─────────────────────────────────────────────
    def _page_attendance(self):
        T = self.T
        outer = self._scrollable()
        tk.Label(outer, text="", bg=T["BG"]).pack(pady=8)

        if not self.roster:
            f = self._card(outer, padx=40, pady=40)
            f.pack(fill="x", padx=24, pady=40)
            tk.Label(f, text="No students yet", font=("Segoe UI", 13, "bold"),
                     fg=T["TEXT2"], bg=T["BG2"]).pack()
            return

        ctrl = self._card(outer, padx=20, pady=16)
        ctrl.pack(fill="x", padx=24, pady=(0, 8))

        r1 = tk.Frame(ctrl, bg=T["BG2"]); r1.pack(fill="x", pady=(0, 8))
        tk.Label(r1, text="Student", font=("Segoe UI", 9), fg=T["TEXT2"],
                 bg=T["BG2"]).pack(anchor="w", pady=(0, 4))
        self.att_var = tk.StringVar()
        names = [f"{s['name']}  —  {s['roll']}" for s in self.roster]
        ttk.Combobox(r1, textvariable=self.att_var,
                     values=names, state="readonly", width=34).pack(anchor="w")

        r2 = tk.Frame(ctrl, bg=T["BG2"]); r2.pack(fill="x")
        now = datetime.date.today()
        self.att_year  = tk.IntVar(value=now.year)
        self.att_month = tk.IntVar(value=now.month)
        for lbl, var, lo, hi in [("Year", self.att_year, 2020, 2035),
                                   ("Month", self.att_month, 1, 12)]:
            f2 = tk.Frame(r2, bg=T["BG2"]); f2.pack(side="left", padx=(0, 16))
            tk.Label(f2, text=lbl, font=("Segoe UI", 9), fg=T["TEXT2"],
                     bg=T["BG2"]).pack(anchor="w", pady=(0, 4))
            tk.Spinbox(f2, from_=lo, to=hi, textvariable=var,
                       width=7, bg=T["BG3"], fg=T["TEXT"],
                       font=("Segoe UI", 10), relief="flat",
                       highlightthickness=1,
                       highlightbackground=T["BORDER"]).pack(anchor="w")
        self._btn(r2, "Show Calendar", self._show_calendar,
                  color=T["ACCENT"], small=True).pack(side="left", pady=(18,0))

        self.cal_frame  = tk.Frame(outer, bg=T["BG"])
        self.cal_frame.pack(fill="x", padx=24, pady=8)
        self.att_stats  = tk.Frame(outer, bg=T["BG"])
        self.att_stats.pack(fill="x", padx=24, pady=4)

    def _show_calendar(self):
        T   = self.T
        sel = self.att_var.get()
        if not sel: return
        roll  = sel.split("—")[-1].strip()
        year  = self.att_year.get()
        month = self.att_month.get()

        for w in self.cal_frame.winfo_children():  w.destroy()
        for w in self.att_stats.winfo_children():  w.destroy()

        if roll not in self.attendance_data:
            self.attendance_data[roll] = {}

        header_card = self._card(self.cal_frame, padx=20, pady=14)
        header_card.pack(fill="x", pady=(0, 10))

        mh = tk.Frame(header_card, bg=T["BG2"]); mh.pack(fill="x", pady=(0, 10))
        tk.Label(mh, text=f"{calendar.month_name[month]} {year}",
                 font=("Segoe UI", 13, "bold"), fg=T["TEXT"], bg=T["BG2"]).pack(side="left")
        for lbl, col in [("P Present", T["ACCENT2"]),
                          ("A Absent", T["RED"]),
                          ("L Leave", T["YELLOW"])]:
            tk.Label(mh, text=f"  {lbl}", font=("Segoe UI", 8),
                     fg=col, bg=T["BG2"]).pack(side="right")

        grid = tk.Frame(header_card, bg=T["BG2"])
        grid.pack(anchor="w")
        days = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        for i, d in enumerate(days):
            tk.Label(grid, text=d, font=("Segoe UI", 8, "bold"), fg=T["TEXT2"],
                     bg=T["BG3"], width=6, pady=5,
                     highlightthickness=1, highlightbackground=T["BORDER"]).grid(
                     row=0, column=i, padx=2, pady=2)

        cal = calendar.monthcalendar(year, month)
        for row_i, week in enumerate(cal):
            for col_i, day in enumerate(week):
                if day == 0:
                    tk.Label(grid, text="", bg=T["BG2"], width=6).grid(
                        row=row_i+1, column=col_i, padx=2, pady=2); continue
                date_str = f"{year}-{month:02d}-{day:02d}"
                status   = self.attendance_data[roll].get(date_str, "")
                col_map  = {"P": T["ATT_P"], "A": T["ATT_A"],
                             "L": T["ATT_L"], "": T["BG3"]}
                fg_map   = {"P": T["ACCENT2"], "A": T["RED"],
                            "L": T["YELLOW"],  "": T["TEXT2"]}
                bg       = col_map.get(status, T["BG3"])
                btn = tk.Button(grid, text=f"{day}\n{status or '·'}",
                    font=("Segoe UI", 8), bg=bg,
                    fg=fg_map.get(status, T["TEXT2"]),
                    width=6, height=2, relief="flat", cursor="hand2",
                    activebackground=T["BG4"],
                    command=lambda ds=date_str, r=roll: self._toggle_att(ds, r))
                btn.grid(row=row_i+1, column=col_i, padx=2, pady=2)

        att = self.attendance_data[roll]
        month_days = {k: v for k, v in att.items()
                      if k.startswith(f"{year}-{month:02d}")}
        p   = sum(1 for v in month_days.values() if v == "P")
        a   = sum(1 for v in month_days.values() if v == "A")
        l   = sum(1 for v in month_days.values() if v == "L")
        tot = p + a + l
        pct = f"{p/tot*100:.0f}%" if tot else "—"

        sr = tk.Frame(self.att_stats, bg=T["BG"]); sr.pack(fill="x")
        for t, v, c in [("Present", str(p), T["ACCENT2"]), ("Absent", str(a), T["RED"]),
                         ("Leave", str(l), T["YELLOW"]),
                         ("Attendance Rate", pct, T["ACCENT"])]:
            f = tk.Frame(sr, bg=T["BG2"], padx=16, pady=12,
                         highlightthickness=1, highlightbackground=T["BORDER"])
            f.pack(side="left", padx=(0, 6))
            tk.Label(f, text=t, font=("Segoe UI", 8), fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w")
            tk.Label(f, text=v, font=("Segoe UI", 16, "bold"), fg=c, bg=T["BG2"]).pack(anchor="w")

    def _toggle_att(self, date_str, roll):
        cycle = {"": "P","P": "A","A": "L","L": ""}
        cur   = self.attendance_data[roll].get(date_str, "")
        nxt   = cycle[cur]
        if nxt == "":
            self.attendance_data[roll].pop(date_str, None)
        else:
            self.attendance_data[roll][date_str] = nxt
        self._show_calendar()

    # ── BATCH UPLOAD ───────────────────────────────────────────
    def _page_batch(self):
        T = self.T
        outer = self._scrollable()
        tk.Label(outer, text="", bg=T["BG"]).pack(pady=8)

        info = self._card(outer, padx=24, pady=18)
        info.pack(fill="x", padx=24, pady=(0, 8))
        tk.Label(info, text="Import students from CSV", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 6))
        cols_needed = "name, roll, " + ", ".join(s.lower().replace(" ", "_") for s in self.subjects) + \
                      ", attendance, study_hours, assignment, previous_marks"
        tk.Label(info, text=f"Required columns:  {cols_needed}",
                 font=("Segoe UI", 9), fg=T["TEXT2"], bg=T["BG2"],
                 wraplength=860).pack(anchor="w")

        bf = tk.Frame(info, bg=T["BG2"]); bf.pack(fill="x", pady=(12, 0))
        self._btn(bf, "  Choose CSV File  ", self._load_batch, color=T["ACCENT"]).pack(side="left")
        self._ghost_btn(bf, "Download Template", self._save_template).pack(side="left", padx=8)

        self.batch_frame = tk.Frame(outer, bg=T["BG"])
        self.batch_frame.pack(fill="both", expand=True, padx=24, pady=8)

    def _save_template(self):
        path = filedialog.asksaveasfilename(defaultextension=".csv",
            filetypes=[("CSV","*.csv")], initialfile="template.csv")
        if not path: return
        row = {"name": "Alice", "roll": "001"}
        for sub in self.subjects:
            row[sub.lower().replace(" ", "_")] = 80
        row.update({"attendance": 85, "study_hours": 3,
                    "assignment": 78, "previous_marks": 75})
        pd.DataFrame([row]).to_csv(path, index=False)
        messagebox.showinfo("Template Saved", f"Saved to:\n{path}")

    def _load_batch(self):
        path = filedialog.askopenfilename(filetypes=[("CSV","*.csv")])
        if not path: return
        for w in self.batch_frame.winfo_children(): w.destroy()
        try:
            raw = pd.read_csv(path); raw.columns = raw.columns.str.lower().str.replace(" ", "_")
            req = {"name", "roll"} | \
                  {s.lower().replace(" ", "_") for s in self.subjects} | \
                  {"attendance", "study_hours", "assignment", "previous_marks"}
            missing = req - set(raw.columns)
            if missing:
                messagebox.showerror("Missing Columns", f"Missing: {', '.join(missing)}"); return

            results = []
            for _, row in raw.iterrows():
                marks = [int(row[s.lower().replace(" ", "_")]) for s in self.subjects]
                total = sum(marks); avg = total / len(marks); grade = calc_grade(avg)
                res, pp, _ = ml_predict(row["attendance"], row["study_hours"],
                                        row["previous_marks"], row["assignment"])
                results.append({
                    "Name": row["name"], "Roll": str(row["roll"]),
                    **{self._subject_label(i): marks[i] for i in range(len(self.subjects))},
                    "Total": total, "Avg": f"{avg:.1f}", "Grade": grade,
                    "ML": res, "Pass%": f"{pp*100:.1f}%"
                })

            T = self.T
            n = len(results); passes = sum(1 for r in results if r["ML"] == "PASS")
            summary = tk.Frame(self.batch_frame, bg=T["BG"]); summary.pack(fill="x", pady=6)
            for t, v, c in [("Processed", str(n), T["TEXT"]),
                             ("PASS", str(passes), T["ACCENT2"]),
                             ("FAIL", str(n-passes), T["RED"])]:
                f = tk.Frame(summary, bg=T["BG2"], padx=16, pady=12,
                             highlightthickness=1, highlightbackground=T["BORDER"])
                f.pack(side="left", padx=(0, 6))
                tk.Label(f, text=t, font=("Segoe UI", 8), fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w")
                tk.Label(f, text=v, font=("Segoe UI", 18, "bold"), fg=c, bg=T["BG2"]).pack(anchor="w")

            cols = list(results[0].keys())
            tv   = self._treeview(self.batch_frame, cols, heights=14)
            for c in cols:
                tv.heading(c, text=c); tv.column(c, width=80, anchor="center")
            for r in results:
                tv.insert("", "end", values=list(r.values()))

            res_df = pd.DataFrame(results)
            self._btn(self.batch_frame, "Export Results",
                      lambda: self._export_df(res_df),
                      color=T["ACCENT2"], small=True).pack(pady=8, anchor="w")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def _export_df(self, df):
        path = filedialog.asksaveasfilename(defaultextension=".csv",
            filetypes=[("CSV","*.csv")], initialfile="batch_predictions.csv")
        if path:
            df.to_csv(path, index=False)
            messagebox.showinfo("Exported", f"Saved to:\n{path}")

    # ── SUBJECTS ───────────────────────────────────────────────
    def _page_subjects(self):
        T = self.T
        outer = self._scrollable()
        tk.Label(outer, text="", bg=T["BG"]).pack(pady=8)

        info = self._card(outer, padx=24, pady=16)
        info.pack(fill="x", padx=24, pady=(0, 8))
        tk.Label(info, text="Manage Subjects", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 4))
        tk.Label(info,
                 text="Rename subjects and assign short codes. Use Add Subject to add extras. "
                      "Names must be non-empty and unique. Codes appear in parentheses e.g. Math (MAT).",
                 font=("Segoe UI", 9), fg=T["TEXT2"], bg=T["BG2"],
                 wraplength=860, justify="left").pack(anchor="w")

        form = self._card(outer, padx=24, pady=20)
        form.pack(fill="x", padx=24, pady=8)

        hr = tk.Frame(form, bg=T["BG2"]); hr.pack(fill="x", pady=(0, 6))
        tk.Label(hr, text="#", font=("Segoe UI", 8, "bold"), fg=T["TEXT3"],
                 bg=T["BG2"], width=3, anchor="w").pack(side="left")
        tk.Label(hr, text="Subject Name", font=("Segoe UI", 8, "bold"), fg=T["TEXT3"],
                 bg=T["BG2"], width=28, anchor="w").pack(side="left", padx=(0, 8))
        tk.Label(hr, text="Short Code", font=("Segoe UI", 8, "bold"), fg=T["TEXT3"],
                 bg=T["BG2"], width=12, anchor="w").pack(side="left")

        self.subj_name_vars = []
        self.subj_code_vars = []
        self.subj_rows_frame = tk.Frame(form, bg=T["BG2"])
        self.subj_rows_frame.pack(fill="x")
        self._render_subject_rows()

        bf = tk.Frame(form, bg=T["BG2"]); bf.pack(fill="x", pady=(14, 0))
        self._btn(bf, "  Save Changes  ", self._save_subjects, color=T["ACCENT2"]).pack(side="left")
        self._btn(bf, "  + Add Subject  ", self._add_subject, color=T["ACCENT"]).pack(side="left", padx=8)
        if len(self.subjects) > 1:
            self._btn(bf, "  - Remove Last  ", self._remove_subject,
                      color=T["RED"]).pack(side="left")

    def _render_subject_rows(self):
        T = self.T
        for w in self.subj_rows_frame.winfo_children():
            w.destroy()
        self.subj_name_vars = []
        self.subj_code_vars = []
        for i in range(len(self.subjects)):
            row = tk.Frame(self.subj_rows_frame, bg=T["BG2"]); row.pack(fill="x", pady=3)
            tk.Label(row, text=str(i+1), font=("Segoe UI", 10),
                     fg=T["TEXT3"], bg=T["BG2"], width=3, anchor="w").pack(side="left")
            nv = tk.StringVar(value=self.subjects[i])
            cv = tk.StringVar(value=self.subject_codes[i] if i < len(self.subject_codes) else "")
            self.subj_name_vars.append(nv)
            self.subj_code_vars.append(cv)
            self._entry(row, nv, 28).pack(side="left", padx=(0, 8))
            self._entry(row, cv, 10).pack(side="left")

    def _add_subject(self):
        name = simpledialog.askstring("Add Subject", "Enter subject name:")
        if not name or not name.strip(): return
        name = name.strip()
        if name in self.subjects:
            messagebox.showerror("Duplicate", "A subject with that name already exists."); return
        code = simpledialog.askstring("Subject Code", f"Short code for '{name}' (optional):", initialvalue="")
        self.subjects.append(name)
        self.subject_codes.append((code or "").strip().upper())
        for s in self.roster:
            s["marks"].append(70)
            s["total"] = sum(s["marks"])
            s["average"] = s["total"] / len(s["marks"])
            s["grade"] = calc_grade(s["average"])
        messagebox.showinfo("Subject Added", f"'{name}' added as subject #{len(self.subjects)}.")
        self._switch("🏷️  Subjects")

    def _remove_subject(self):
        if len(self.subjects) <= 1:
            messagebox.showinfo("Minimum", "At least 1 subject is required."); return
        name = self.subjects[-1]
        if not messagebox.askyesno("Remove Subject",
                                   f"Remove '{name}'? This will delete its marks from all students."):
            return
        self.subjects.pop()
        if self.subject_codes: self.subject_codes.pop()
        for s in self.roster:
            if s["marks"]: s["marks"].pop()
            s["total"] = sum(s["marks"])
            s["average"] = s["total"] / len(s["marks"]) if s["marks"] else 0
            s["grade"] = calc_grade(s["average"])
        self._switch("🏷️  Subjects")

    def _save_subjects(self):
        new_names = [v.get().strip() for v in self.subj_name_vars]
        new_codes = [v.get().strip().upper() for v in self.subj_code_vars]
        if any(not n for n in new_names):
            messagebox.showerror("Invalid", "Subject names cannot be empty."); return
        if len(set(new_names)) != len(new_names):
            messagebox.showerror("Duplicate", "Subject names must be unique."); return
        self.subjects      = new_names
        self.subject_codes = new_codes
        messagebox.showinfo("Saved", "Subject settings saved.")
        self._switch("🏷️  Subjects")

    # ── WHAT-IF ────────────────────────────────────────────────
    def _page_whatif(self):
        T = self.T
        outer = self._scrollable()
        tk.Label(outer, text="", bg=T["BG"]).pack(pady=8)

        base_card = self._card(outer, padx=24, pady=20)
        base_card.pack(fill="x", padx=24, pady=(0, 8))
        tk.Label(base_card, text="Baseline Profile", font=("Segoe UI", 10, "bold"),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 10))

        self.wi_att  = tk.IntVar(value=75)
        self.wi_hrs  = tk.DoubleVar(value=2.0)
        self.wi_mrk  = tk.IntVar(value=60)
        self.wi_asgn = tk.IntVar(value=65)

        br = tk.Frame(base_card, bg=T["BG2"]); br.pack(fill="x")
        for lbl, var, lo, hi in [
            ("Attendance %",  self.wi_att,  0,   100),
            ("Study Hrs/Day", self.wi_hrs,  0.0, 10.0),
            ("Prev Marks %",  self.wi_mrk,  0,   100),
            ("Assignment %",  self.wi_asgn, 0,   100),
        ]:
            f = tk.Frame(br, bg=T["BG2"]); f.pack(side="left", padx=(0, 20))
            tk.Label(f, text=lbl, font=("Segoe UI", 9), fg=T["TEXT2"],
                     bg=T["BG2"]).pack(anchor="w", pady=(0, 4))
            self._spin(f, var, lo, hi).pack(anchor="w")

        vf_card = self._card(outer, padx=24, pady=16)
        vf_card.pack(fill="x", padx=24, pady=8)
        tk.Label(vf_card, text="Vary this feature", font=("Segoe UI", 9),
                 fg=T["TEXT2"], bg=T["BG2"]).pack(anchor="w", pady=(0, 6))
        vf_row = tk.Frame(vf_card, bg=T["BG2"]); vf_row.pack(fill="x")
        self.wi_feat = tk.StringVar(value=ML_FEATURES[0])
        ttk.Combobox(vf_row, textvariable=self.wi_feat,
                     values=ML_FEATURES, state="readonly", width=24).pack(side="left", padx=(0, 10))
        self._btn(vf_row, "  Run Analysis  ", self._run_whatif,
                  color=T["ACCENT"], small=True).pack(side="left")

        self.wi_result = tk.Frame(outer, bg=T["BG"])
        self.wi_result.pack(fill="both", expand=True, padx=24, pady=8)

    def _run_whatif(self):
        T    = self.T
        b_att = self.wi_att.get(); b_hrs = self.wi_hrs.get()
        b_mrk = self.wi_mrk.get(); b_asgn= self.wi_asgn.get()
        feat  = self.wi_feat.get(); fi = ML_FEATURES.index(feat)

        hi    = 10.0 if feat == "Study Hrs/Day" else 100
        sweep = np.linspace(0, hi, 40)
        probs = []
        for v in sweep:
            row = [b_att, b_hrs, b_mrk, b_asgn]; row[fi] = v
            _, pp, _ = ml_predict(*row); probs.append(pp)

        for w in self.wi_result.winfo_children(): w.destroy()

        _, base_p, _ = ml_predict(b_att, b_hrs, b_mrk, b_asgn)
        bp_color = T["ACCENT2"] if base_p > 0.5 else T["RED"]

        bc = self._card(self.wi_result, padx=20, pady=16)
        bc.pack(fill="x", pady=(0, 8))
        tk.Label(bc, text=f"Baseline pass probability:  {base_p*100:.1f}%",
                 font=("Segoe UI", 12, "bold"), fg=bp_color, bg=T["BG2"]).pack(anchor="w")
        pb_bg = tk.Frame(bc, bg=T["BG3"], height=6)
        pb_bg.pack(fill="x", pady=(6, 0))
        pb_bg.pack_propagate(False)
        tk.Frame(pb_bg, bg=bp_color, height=6).place(x=0, y=0, relwidth=base_p)

        W, H = 720, 210
        cv = tk.Canvas(self.wi_result, width=W, height=H,
                       bg=T["BG2"], highlightthickness=1,
                       highlightbackground=T["BORDER"])
        cv.pack(anchor="w", pady=8)

        for i in range(5):
            y = H - int((H-36)*i/4) - 18
            cv.create_line(36, y, W-10, y, fill=T["BORDER"], width=1)
            cv.create_text(28, y, text=f"{i*25}%", fill=T["TEXT2"], font=("Segoe UI", 7))

        y50 = H - int((H-36)*0.5) - 18
        cv.create_line(36, y50, W-10, y50, fill=T["LINE_DIM"], dash=(5,3), width=1)

        pts = []
        for i, (v, p) in enumerate(zip(sweep, probs)):
            x = 40 + int((W-60)*i/(len(sweep)-1))
            y = H - int((H-36)*p) - 18
            pts.append((x, y))
        for i in range(len(pts)-1):
            col = T["ACCENT2"] if probs[i] > 0.5 else T["RED"]
            cv.create_line(pts[i][0], pts[i][1], pts[i+1][0], pts[i+1][1],
                           fill=col, width=2)

        n_labels = 6
        for i in range(n_labels):
            xi = int((len(sweep)-1)*i/(n_labels-1))
            xp = 40 + int((W-60)*xi/(len(sweep)-1))
            cv.create_text(xp, H-6, text=f"{sweep[xi]:.0f}", fill=T["TEXT2"],
                           font=("Segoe UI", 7))
        cv.create_text(W//2, H+6, text=feat, fill=T["TEXT2"], font=("Segoe UI", 8))

        threshold_val = next((sweep[i] for i, p in enumerate(probs) if p >= 0.5), None)
        if threshold_val is not None:
            insight = self._card(self.wi_result, padx=20, pady=12)
            insight.pack(fill="x", pady=(0, 8))
            tk.Label(insight,
                     text=f"Pass threshold reached when {feat} = {threshold_val:.1f}",
                     font=("Segoe UI", 10, "bold"), fg=T["YELLOW"], bg=T["BG2"]).pack(anchor="w")
        else:
            insight = self._card(self.wi_result, padx=20, pady=12)
            insight.pack(fill="x", pady=(0, 8))
            tk.Label(insight,
                     text="Pass probability stays below 50% across the full range of this feature.",
                     font=("Segoe UI", 10, "bold"), fg=T["RED"], bg=T["BG2"]).pack(anchor="w")


if __name__ == "__main__":
    App().mainloop()