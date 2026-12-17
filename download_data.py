"""
download_data.py
Skrip bantu opsional untuk mengunduh dataset Titanic (train.csv) dari mirror publik GitHub
apabila pengguna belum mengunduh manual dari Kaggle.
"""

from pathlib import Path
import urllib.request
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
SAMPLE_TEST_PATH = DATA_DIR / "test.csv"

PUBLIC_TRAIN_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)


def download_titanic_dataset() -> Path:
    """Mengunduh dataset Titanic berlabel (891 baris) dan membuat contoh test.csv jika belum ada."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Mengunduh dataset Titanic dari: {PUBLIC_TRAIN_URL}")
    urllib.request.urlretrieve(PUBLIC_TRAIN_URL, TRAIN_PATH)

    df = pd.read_csv(TRAIN_PATH)
    print(f"Berhasil menyimpan {TRAIN_PATH} ({df.shape[0]} baris x {df.shape[1]} kolom).")

    if not SAMPLE_TEST_PATH.exists():
        sample_test = df.drop(columns=["Survived"]).head(50).copy()
        sample_test.to_csv(SAMPLE_TEST_PATH, index=False)
        print(
            f"Membuat contoh {SAMPLE_TEST_PATH} (50 baris tanpa label) untuk pengujian Batch Prediction. "
            "Anda tetap disarankan menggantinya dengan test.csv asli dari Kaggle."
        )
    return TRAIN_PATH


if __name__ == "__main__":
    download_titanic_dataset()
