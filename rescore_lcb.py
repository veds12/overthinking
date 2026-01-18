#!/usr/bin/env python3
"""
Rescore an existing LCB JSONL file (fixes records where scoring was broken).

Usage:
    python rescore_lcb.py runs/qwen3_4b_lcb.jsonl runs/qwen3_4b_lcb_rescored.jsonl
"""
import json
import sys
from tqdm import tqdm

def main():
    if len(sys.argv) != 3:
        print("Usage: python rescore_lcb.py <input.jsonl> <output.jsonl>")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    from RSA.rewards.code import compute_score
    
    print(f"Rescoring {input_path}...")
    with open(input_path) as f_in, open(output_path, 'w') as f_out:
        for line in tqdm(f_in, desc="Rescoring"):
            rec = json.loads(line)
            
            # Only rescore LCB records (they have dict gold)
            if isinstance(rec.get('gold'), dict):
                try:
                    score = int(compute_score(rec['text'], rec['gold'], continuous=False))
                    rec['correct'] = score
                except Exception as e:
                    print(f"\nWarning: scoring failed for {rec.get('prompt_id')}: {e}")
                    rec['correct'] = 0
            
            f_out.write(json.dumps(rec, ensure_ascii=False) + '\n')
    
    print(f"✓ Rescored file saved to {output_path}")
    print("\nNow run metrics:")
    print(f"  python benchmark.py metrics --inputs {output_path} --tau 0.8 --out_summary {output_path.replace('.jsonl', '_summary.json')}")

if __name__ == '__main__':
    main()
