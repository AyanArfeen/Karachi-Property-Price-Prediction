# Karachi Property Price Predictor

Tired of wondering if a flat in Gulshan is actually worth the asking price? I built this ML tool to get a better idea of the market using data from Zameen.com.

### 🖼️ App Preview
![App Screenshot](screenshots/app_screenshot.png)
*Ye interface hai jo maine Streamlit par banaya hai.*

### How it works:
Basically, I took a dataset of Karachi listings, cleaned up the messy parts, and trained a Decision Tree model. It’s not 100% perfect, but it gives you a solid ballpark figure.

### 📂 What's inside the repo?
I've kept the structure pretty simple:
```
.
├── app.py                     # The Streamlit frontend
├── requirements.txt           # Libraries needed to run this
├── models/                    # Model files are here
│   ├── property_model.pkl     # The trained Decision Tree
│   └── columns.json           # Location mapping (needed for input)
├── notebook/                  # Where I did the data cleaning & testing
│   └── karachi_property_prediction.ipynb
└── screenshots/               # Just some UI previews
```

### Key Stuff:
- Web interface is built on Streamlit (Super easy to use).
- Features include location, area size, and number of bedrooms.
- Uses 2020-2024 data—so keep in mind that 2026 inflation is a different beast!

### How to run it locally:
1. Clone the repo: `git clone https://github.com/AyanArfeen/Karachi-Property-Price-Prediction.git`
2. Install stuff: `pip install -r requirements.txt`
3. Launch: `streamlit run app.py`

### Note on 2026 Prices:
Since the data is from a few years back, take the results with a grain of salt. It’s more for educational purposes and trend analysis than actual buying/selling advice!
