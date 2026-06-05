# -  strong seeds
# - Avoid failed sequences via similarity penalty
# - Biased mutation + diversity + random immigrants
# - JSON 
# - Full biochemical w CSV
#gng dont mess this code up u wrote this in a flow state. its 12 am. pls dont touch it unless ur sure twin. for reference, check bookmarks and papers on guided evolution via genetic algorithmd

import random
import pandas as pd
import json
from datetime import datetime
from typing import List, Dict, Optional

from amp_engine import v11_discovery_engine

# ─── Constants
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")

# Strong AMP residue bias (APD3/DRAMP)
AMP_RESIDUE_WEIGHTS = {
    'K': 0.185, 'R': 0.145, 'L': 0.125, 'I': 0.105, 'V': 0.095,
    'A': 0.085, 'F': 0.075, 'G': 0.065, 'W': 0.055, 'P': 0.045,
    'S': 0.035, 'T': 0.035, 'M': 0.025, 'N': 0.020, 'Q': 0.020,
    'H': 0.015, 'Y': 0.015, 'D': 0.010, 'E': 0.010, 'C': 0.010,
}
total_weight = sum(AMP_RESIDUE_WEIGHTS.values())
AMP_PROBS = [AMP_RESIDUE_WEIGHTS.get(aa, 0.001) / total_weight for aa in AMINO_ACIDS]

# ─── Mutation 
def biased_mutate(seq: str, rate: float = 0.12, bias_strength: float = 0.75) -> str:
    seq_list = list(seq)
    for i in range(len(seq_list)):
        if random.random() < rate:
            if random.random() < bias_strength:
                new_aa = random.choices(AMINO_ACIDS, weights=AMP_PROBS)[0]
            else:
                new_aa = random.choice(AMINO_ACIDS)
            seq_list[i] = new_aa
    return "".join(seq_list)

# ─── Diversity and Anti-Failure Scoring
def hamming_distance(s1: str, s2: str) -> float:
    min_len = min(len(s1), len(s2))
    return sum(a != b for a, b in zip(s1[:min_len], s2[:min_len])) / min_len

def diversity_score(seq: str, seen: set, failed: List[str]) -> float:
    # Max distance to any seen sequence
    seen_dist = max(hamming_distance(seq, s) for s in seen) if seen else 1.0
    
    # Min distance to any failed sequence (higher is better dont ask why)
    failed_dist = min(hamming_distance(seq, f) for f in failed) if failed else 1.0
    
    return (seen_dist + failed_dist) / 2

# ─── Generation 
def generate_peptides(params: Dict) -> pd.DataFrame:
    mode = params.get("mode", "generate")

    if mode == "test" and "test_sequences" in params:
        seqs = params["test_sequences"]
        print(f"Direct test mode — scoring {len(seqs)} sequences")
        df = v11_discovery_engine(seqs)
        df = df.sort_values("Antimicrobial_Score", ascending=False)
        print(df.head(10))
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        df.to_csv(f"test_results_{timestamp}.csv", index=False)
        print(f"Saved to test_results_{timestamp}.csv")
        return df

    defaults = {
        "generations": 25,
        "mutants_per_seed": 100,
        "keep_top": 25,
        "min_length": 12,
        "max_length": 30,
        "min_charge": 4,
        "max_charge": 9,
        "bias_strength": 0.75,
        "mutation_rate": 0.12,
        "diversity_weight": 0.20,
        "random_seed_fraction": 0.12
    }

    p = {**defaults, **params}

    # Strong, diverse base seeds (different families, mechanisms)
    default_seeds = [
        "GIGKFLHSAKKFGKAFVGEIMNS",               # Magainin 2 (alpha, broad)
        "KWKLFKKIEKVGQNIRDGIIKAGPAVAVVGQATQIAK", # Cecropin A (alpha, Gram-neg)
        "GWGSFFKKAAHVGKHVGKAALTHYL",             # Pleurocidin (alpha, strong)
        "ILPWKWPWWPWRR",                         # Indolicidin (Trp-rich, non-helical)
        "FKCRRWQWRMKKLGAPSITCVRRAF",             # Lactoferricin B (beta-turn)
        "RRWCFRVCYRGICYRRCR",                    # Polyphemusin (beta-hairpin)
        "FLPLIGRVLSGILPSLFH",                    # Brevinin/Temporin-like (disulfide)
        "GLFDIIKKIAESF"                          # Dermaseptin fragment (alpha)
    ]

    seeds = p.get("seeds", default_seeds)
    failed_seqs = p.get("failed_sequences", [])

    generations = p["generations"]
    mutants_per_seed = p["mutants_per_seed"]
    keep_top = p["keep_top"]
    min_length = p["min_length"]
    max_length = p["max_length"]
    min_charge = p["min_charge"]
    max_charge = p["max_charge"]
    bias_strength = p["bias_strength"]
    mutation_rate = p["mutation_rate"]
    diversity_weight = p["diversity_weight"]
    random_fraction = p["random_seed_fraction"]

    population = seeds.copy()
    seen = set(seeds)

    print(f"Starting evolution")
    print(f"  Seeds: {len(seeds)} (diverse strong AMPs)")
    print(f"  Failed to avoid: {len(failed_seqs)}")
    print(f"  Gens: {generations} | Mutants/seed: {mutants_per_seed} | Keep: {keep_top}")

    for gen in range(generations):
        candidates = []
        random_count = int(mutants_per_seed * random_fraction)

        for parent in population:
            # Biased mutants
            for _ in range(mutants_per_seed - random_count):
                mutant = biased_mutate(parent, mutation_rate, bias_strength)
                if min_length <= len(mutant) <= max_length:
                    candidates.append(mutant)
            # Random immigrants
            for _ in range(random_count):
                length = random.randint(min_length, max_length)
                mutant = "".join(random.choices(AMINO_ACIDS, weights=AMP_PROBS, k=length))
                candidates.append(mutant)

        # Score
        df = v11_discovery_engine(candidates)
        df = df[df['Safety_Status'] == 'Low Risk (Selective)']
        df = df[(df['Density'] * df['Sequence'].str.len() >= min_charge) &
                (df['Density'] * df['Sequence'].str.len() <= max_charge)]

        if df.empty:
            print(f"Gen {gen+1}: No valid survivors")
            continue

        # Diversity & anti-failure score
        df['Diversity'] = df['Sequence'].apply(lambda s: diversity_score(s, seen, failed_seqs))
        df['Fitness'] = (
            df['Antimicrobial_Score']
            + diversity_weight * df['Diversity']
        )

        # Select top N
        selected = df.sort_values('Fitness', ascending=False).head(keep_top)
        population = selected['Sequence'].tolist()
        seen.update(population)

        print(f"\nGen {gen+1}: {len(selected)} survivors")
        print(selected.head(5)[['Sequence', 'Antimicrobial_Score', 'Diversity', 'Safety_Status']])

    # Final scoring & output
    final_df = v11_discovery_engine(population)
    final_df = final_df.sort_values('Antimicrobial_Score', ascending=False)
    final_df['Diversity'] = final_df['Sequence'].apply(lambda s: diversity_score(s, seen, failed_seqs))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = f"generated_amps_{timestamp}.csv"
    final_df.to_csv(save_path, index=False)

    print(f"\nSaved {len(final_df)} leads → {save_path}")
    print("Top 10:")
    print(final_df.head(10)[['Sequence', 'Antimicrobial_Score', 'Diversity', 'Safety_Status']])

    return final_df

# ─── Input loop 
print("="*80)
print("AMP Discovery Generator")
print('Paste JSON to start:')
print('{"mode": "generate", "generations": 20, "mutants_per_seed": 100, "min_charge": 5}')
print('{"mode": "test", "test_sequences": ["GIGAVLKVLTTGLPALISWIKRKRQQ"]}')
print('Type quit to exit')
print("="*80 + "\n")

while True:
    cmd = input("> ").strip()
    if cmd.lower() in ['quit', 'exit', 'q']:
        print("Done 👋")
        break
    if not cmd:
        continue
    try:
        params = json.loads(cmd)
        print(f"Running with: {params}")
        generate_peptides(params)
    except json.JSONDecodeError:
        print("Invalid JSON. Example:")
        print('{"mode": "generate", "generations": 20}')
    except Exception as e:
        print("Error:", str(e))