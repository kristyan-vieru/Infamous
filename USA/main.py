import json
import sys
import pandas as pd

def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else "test-input.json"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "test-output.json"

    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    calib_text = data["calibration"]["text"]
    calib_ids = data["calibration"]["token_ids"]
    challenge_ids = data["challenge"]["token_ids"]

    tokenizer_id = "cl100k_base"
    decoded_message = ""

    try:
        import tiktoken
        for enc_name in ["p50k_base", "cl100k_base", "r50k_base", "o200k_base", "gpt2"]:
            enc = tiktoken.get_encoding(enc_name)
            if enc.encode(calib_text, allowed_special="all") == calib_ids:
                tokenizer_id = enc_name
                decoded_message = enc.decode(challenge_ids)
                break
    except Exception:
        pass

    output_data = {
        "tokenizer_id": tokenizer_id,
        "decoded_message": decoded_message
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

if __name__ == "__main__":
    main()