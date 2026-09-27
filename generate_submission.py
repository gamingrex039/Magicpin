import os
import json
from pathlib import Path

# Provide a dummy key just so genai.Client() doesn't crash on import
os.environ["GEMINI_API_KEY"] = os.environ.get("GEMINI_API_KEY", "dummy_key_for_import")

from bot import generate_composition

def main():
    base_dir = Path(r"C:\Users\Dell\.gemini\antigravity\scratch\magicpin-ai-challenge\dataset\expanded")
    
    # Load all triggers
    trigger_files = sorted(list((base_dir / "triggers").glob("*.json")))[:30]
    
    out_file = Path(r"C:\Users\Dell\.gemini\antigravity\scratch\magicpin-ai-challenge\submission.jsonl")
    
    print(f"Generating for {len(trigger_files)} triggers...")
    
    with open(out_file, "w", encoding="utf-8") as f:
        for idx, t_file in enumerate(trigger_files):
            with open(t_file, encoding="utf-8") as tf:
                trigger = json.load(tf)
                
            merchant_id = trigger.get("merchant_id")
            customer_id = trigger.get("customer_id")
            
            with open(base_dir / "merchants" / f"{merchant_id}.json", encoding="utf-8") as mf:
                merchant = json.load(mf)
                
            category_slug = merchant.get("category_slug")
            with open(base_dir / "categories" / f"{category_slug}.json", encoding="utf-8") as cf:
                category = json.load(cf)
                
            customer = None
            if customer_id:
                with open(base_dir / "customers" / f"{customer_id}.json", encoding="utf-8") as c_f:
                    customer = json.load(c_f)
                    
            res = generate_composition(category, merchant, trigger, customer)
            
            # Format expected: {"test_id": "T01", "body": "...", "cta": "...", "send_as": "...", "suppression_key": "...", "rationale": "..."}
            submission = {
                "test_id": f"T{idx+1:02d}",
                "body": res.get("body", "Hello, this is a placeholder message."),
                "cta": res.get("cta", "open_ended"),
                "send_as": res.get("send_as", "vera"),
                "suppression_key": trigger.get("suppression_key", ""),
                "rationale": res.get("rationale", "Generated fallback rationale")
            }
            f.write(json.dumps(submission) + "\n")
            print(f"Generated T{idx+1:02d}")
            
    print("Done! Check submission.jsonl")

if __name__ == "__main__":
    main()
