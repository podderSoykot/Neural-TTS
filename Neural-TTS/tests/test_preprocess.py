from src import preprocess

def test_text_cleaning():
    text = "Hello, World!!!"
    cleaned = preprocess.clean_text(text)
    assert cleaned.islower()
    assert "," not in cleaned
