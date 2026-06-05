import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pandas as pd
import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis
import re
from peptides import Peptide


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, pos_weight=None, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1 - pt)**self.gamma * BCE_loss
        if self.pos_weight is not None:
            F_loss = torch.where(targets == 1, F_loss * self.pos_weight, F_loss)
        return torch.mean(F_loss) if self.reduction == 'mean' else torch.sum(F_loss)

class PeptideBiLSTMV5(nn.Module):
    def __init__(self, input_dim=3, global_dim=261, hidden_dim=256, num_layers=3, dropout=0.4):
        super().__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.bilstm = nn.LSTM(hidden_dim, hidden_dim//2, num_layers, bidirectional=True, batch_first=True, dropout=dropout)
        self.attention = nn.Linear(hidden_dim, 1)
        self.global_fc = nn.Linear(global_dim, 128)
        self.fusion = nn.Linear(hidden_dim + 128, 64)
        self.classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1)
        )

    def forward(self, x_per_residue, x_global):
        x = self.embedding(x_per_residue)
        lstm_out, _ = self.bilstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out), dim=1)
        x_trans = torch.sum(lstm_out * attn_weights, dim=1)
        x_glob = F.relu(self.global_fc(x_global))
        x_fused = torch.cat([x_trans, x_glob], dim=1)
        x_fused = F.relu(self.fusion(x_fused))
        return self.classifier(x_fused)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PeptideBiLSTMV5(global_dim=261).to(device)

criterion = FocalLoss(alpha=0.5, gamma=2.0, pos_weight=torch.tensor(2.0).to(device))
optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

print(f'PeptideBiLSTMV5 model reconstructed on {device}. Loss, Optimizer, and Scheduler initialized.')


# 1. AA Properties and Sequence-to-Tensor
normalized_aa_props = {
    'A': [0.62, 0.0, 1.0], 'R': [-2.53, 1.0, 5.0], 'N': [-0.78, 0.0, 3.0],
    'D': [-0.9, -1.0, 3.0], 'C': [0.29, 0.0, 2.0], 'Q': [-0.85, 0.0, 4.0],
    'E': [-0.74, -1.0, 4.0], 'G': [0.48, 0.0, 0.0], 'H': [-0.4, 0.1, 4.0],
    'I': [1.38, 0.0, 4.0], 'L': [1.06, 0.0, 4.0], 'K': [-1.5, 1.0, 4.0],
    'M': [0.64, 0.0, 4.0], 'F': [1.19, 0.0, 6.0], 'P': [0.12, 0.0, 3.0],
    'S': [-0.18, 0.0, 2.0], 'T': [-0.05, 0.0, 3.0], 'W': [0.81, 0.0, 8.0],
    'Y': [0.26, 0.0, 7.0], 'V': [1.08, 0.0, 3.0]
}

def sequence_to_tensor(sequence, max_len=60):
    seq_len = min(len(str(sequence)), max_len)
    tensor = torch.zeros(max_len, 3)
    for i in range(seq_len):
        aa = str(sequence)[i].upper()
        tensor[i] = torch.tensor(normalized_aa_props.get(aa, [0.0, 0.0, 0.0]))
    return tensor

# 2. Propensity Scales
LEVITT_HELIX = {'A': 1.29, 'C': 1.11, 'D': 1.04, 'E': 1.44, 'F': 1.07, 'G': 0.56, 'H': 1.22, 'I': 1.08, 'K': 1.23, 'L': 1.30, 'M': 1.47, 'N': 0.90, 'P': 0.52, 'Q': 1.27, 'R': 0.96, 'S': 0.82, 'T': 0.82, 'V': 0.91, 'W': 0.99, 'Y': 0.72}

# 3. Feature Extraction Helpers
def get_kmer_features(seq, k=2):
    AA_GROUPS = {'K': 'Cat', 'R': 'Cat', 'H': 'Cat', 'D': 'Ani', 'E': 'Ani', 'F': 'Hyd', 'I': 'Hyd', 'L': 'Hyd', 'V': 'Hyd', 'M': 'Hyd', 'W': 'Hyd', 'A': 'Hyd', 'N': 'Pol', 'Q': 'Pol', 'S': 'Pol', 'T': 'Pol', 'Y': 'Pol', 'G': 'Pol', 'P': 'Spe', 'C': 'Spe'}
    groups = [AA_GROUPS.get(aa, 'Unk') for aa in seq]
    kmers = ['-'.join(groups[i:i+k]) for i in range(len(groups)-k+1)]
    if not kmers: return {}
    counts = pd.Series(kmers).value_counts(normalize=True).to_dict()
    return {f"{k}mer_{kmer}": val for kmer, val in counts.items()}

def extract_robust_features(seq):
    try:
        seq_clean = re.sub(r'[^ACDEFGHIKLMNPQRSTVWY]', '', str(seq).upper())
        if len(seq_clean) < 5: return None
        p = Peptide(seq_clean)
        analysis = ProteinAnalysis(seq_clean)
        res = {'sequence': seq_clean}
        try: res.update(p.descriptors())
        except: pass
        res.update({'charge_7.4': p.charge(pH=7.4), 'hm_100': p.hydrophobic_moment(angle=100), 'alpha_helix_fraction': analysis.secondary_structure_fraction()[0]})
        res.update(get_kmer_features(seq_clean, k=2))
        res.update(get_kmer_features(seq_clean, k=3))
        return res
    except: return None

def calculate_boosted_features(seq):
    feats = extract_robust_features(seq)
    if feats is None: return None
    seq_str = str(seq).upper()
    n = len(seq_str)
    res = feats.copy()
    n_term_5 = seq_str[:5]
    n_term_charge = Peptide(n_term_5).charge(pH=7.4) if len(n_term_5) > 0 else 0.0
    charge = res.get('charge_7.4', 0.0)
    res['Deep_Anchoring_W'] = int('W' in seq_str[int(n*0.6):])
    res['N_term_Charge_Gradient'] = n_term_charge / charge if charge != 0 else 0.0
    return res

print('Feature extraction pipeline and AA properties restored.')

def v11_discovery_engine(sequences):
    """
    AMP Discovery Engine v11: Gendarme Final Overhaul.
    Integrates Aromatic Shields, Tightened Inert Helix blocks, and Periodicity Sentinels.
    """
    results = []
    GLOBAL_DIM = 261
    model.eval()

    # 1. Determine feature alignment independently using a sample sequence
    sample_seq = "ALRKKLRR"
    sample_feats = calculate_boosted_features(sample_seq)
    feat_keys = [k for k, v in sample_feats.items() if isinstance(v, (int, float, bool)) and k != 'target']

    for seq in sequences:
        seq = seq.upper().strip()
        n = len(seq)
        if n < 5: continue

        # 2. Extract 261 biophysical features
        feats = calculate_boosted_features(seq)
        if feats is None: continue

        # 3. Alignment to 261-dim Model Input Vector
        numeric_vals = [float(feats.get(k, 0.0)) for k in feat_keys]
        if len(numeric_vals) < GLOBAL_DIM:
            numeric_vals.extend([0.0] * (GLOBAL_DIM - len(numeric_vals)))
        else:
            numeric_vals = numeric_vals[:GLOBAL_DIM]

        # 4. Perform Model Inference
        per_res = sequence_to_tensor(seq).unsqueeze(0).to(device)
        global_feat = torch.tensor([numeric_vals], dtype=torch.float32).to(device)

        with torch.no_grad():
            logits = model(per_res, global_feat).squeeze()
            raw_prob = torch.sigmoid(logits).item()

        # 5. Extract Metrics for Gendarme v11 Gates
        hm = feats.get('hm_100', 0.0)
        charge = feats.get('charge_7.4', 0.0)
        helix_frac = feats.get('alpha_helix_fraction', 0.0)
        si = hm * helix_frac
        charge_density = charge / n
        #EXTRA STUFF FOR HYDROPHOBIC FRACTIONS(SHORT CATIONIC HELICES)
        hydrophobic_residues = set('AVLIMFWPG')  # standard hydrophobic set
        hydro_count = sum(1 for aa in seq if aa in hydrophobic_residues)
        hydrophobic_fraction = hydro_count / n if n > 0 else 0.0

        # Aromatic Shield Check (F, W, Y)
        aromatic_count = sum(seq.count(aa) for aa in 'FWY')

        # Periodicity Score (SD of 2-mer counts)
        kmers_2 = [seq[i:i+2] for i in range(len(seq)-1)]
        if kmers_2:
            counts = pd.Series(kmers_2).value_counts()
            periodicity_score = counts.std() if len(counts) > 1 else 10.0
        else:
            periodicity_score = 0.0

        # Lethal Fingerprint Components
        start, end = int(0.3 * n), int(0.7 * n)
        has_proline_kink = 'P' in seq[start:end+1]
        deep_w = feats.get('Deep_Anchoring_W', 0)
        charge_grad = feats.get('N_term_Charge_Gradient', 0.0)


        # 6. Hierarchical Gendarme v11 Logic
        # Rule A: High Risk (Lethal) - Melittin Gate
        if has_proline_kink and (deep_w == 1) and (charge_grad < 0.1):
            status, score = 'High Risk (Lethal)', raw_prob * 0.08

        # Rule B: High Risk (Polymer)
        elif (charge_density > 0.7) and (hm < 0.2):
            status, score = 'High Risk (Polymer)', raw_prob * 0.05
        #RULE F: SHORT CATIONIC HELICES 
        elif n <= 30 and charge_density > 0.18 and  helix_frac > 0.5:
            status, score = 'High Risk (Short Polymer)', raw_prob * 0.05

        # Rule C: High Risk (Inert Helix) - Strengthened SI gate
        elif (si < 0.08) and (helix_frac > 0.6):
            status, score = 'High Risk (Inert Helix)', raw_prob * 0.10

        # Rule D: High Risk (Aromatic Leak)
        elif (charge_density > 0.4) and (aromatic_count == 0):
            status, score = 'High Risk (Aromatic Leak)', raw_prob * 0.10

        # Rule E: High Risk (Periodic)
        elif (n > 10) and (len(set(kmers_2)) < 4) and (periodicity_score > 1.5):
            status, score = 'High Risk (Periodic)', raw_prob * 0.05
        

        # Rule G: Low Risk (Selective) - Tightened Thresholds
        elif (raw_prob >= 0.90) and (si > 0.18):
            status, score = 'Low Risk (Selective)', min(1.0, raw_prob * 1.1)

        # Rule H: Moderate/Neutral
        else:
            status, score = 'Moderate/Neutral', raw_prob
        if status == 'High Risk (Lethal)' and 'C' in seq and seq.count('C') >= 2:
            status, score = 'Moderate/Neutral (Disulfide-rich AMP)', raw_prob * 0.5

        results.append({
            "Sequence": seq,
            "Antimicrobial_Score": round(float(score), 4),
            "HM": round(float(hm), 3),
            "SI": round(float(si), 3),
            "Density": round(float(charge_density), 3),
            "Helix": round(float(helix_frac), 3),
            "Safety_Status": status
        })

    return pd.DataFrame(results)

print("v11 Discovery Engine (Gendarme Final Overhaul) defined.")

#calling on the gendarme overhaul
model_path = r"C:\Users\hp\Documents\BioTransformer\content\best_model_300_epochs.pt"  

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print("Model loaded successfully on CPU!")
