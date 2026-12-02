# Password Strength Classifier (Fixed Folder)

## How to Run
1. Install dependencies:
   `pip install -r requirements.txt`
2. Place `data.csv` inside this folder and train the model:
   `python train.py`
3. Start the server (serves both the frontend and `/predict` API on port 8000):
   `uvicorn backend.app:app --reload --port 8000`
4. Open `http://127.0.0.1:8000/` in your browser.
