import numpy as np

class ConceptAttentionScratch:
    def __init__(self, backward_graph, skill_names, window_size=8, temperature=0.8):
        self.backward_graph = {float(k): [float(x) for x in v] for k, v in backward_graph.items()}
        self.skill_names = {float(k): v for k, v in skill_names.items()}
        self.window_size = window_size
        self.temperature = temperature

    def _softmax(self, scores):
        shifted = (scores - np.max(scores)) / self.temperature
        exp_s = np.exp(shifted)
        return exp_s / (np.sum(exp_s) + 1e-9)

    def compute_attention(self, history_list, curr_skill, curr_diff, curr_mastery, curr_streak):
        if not history_list:
            return np.array([]), []
        recent = history_list[-self.window_size:]
        curr_skill = float(curr_skill)
        prereqs = set(self.backward_graph.get(curr_skill, []))
        q_vec = np.array([curr_diff, curr_mastery, curr_streak], dtype=np.float64)
        scores = []
        labels = []
        n_hist = len(recent)
        for idx_pos, item in enumerate(recent):
            h_skill = float(item["skill_id"])
            k_vec = np.array([item.get("difficulty", 0.5), item["bkt_mastery"], float(item["correct"])], dtype=np.float64)
            dot_sim = np.dot(q_vec, k_vec) / np.sqrt(3.0)
            same_boost = 0.8 if h_skill == curr_skill else 0.0
            prereq_boost = 1.0 if h_skill in prereqs else 0.0
            err_boost = 0.6 if item["correct"] == 0 else 0.0
            decay = -0.08 * (n_hist - 1 - idx_pos)
            scores.append(dot_sim + same_boost + prereq_boost + err_boost + decay)
            s_name = self.skill_names.get(h_skill, f"Skill {int(h_skill)}")
            status = "Correct" if item["correct"] == 1 else "Wrong"
            labels.append(f"Step -{n_hist - idx_pos}: {s_name[:22]} ({status})")
        return self._softmax(np.array(scores, dtype=np.float64)), labels

def compute_kl_dissonance(p_expected, q_observed, threshold=0.45):
    p = float(np.clip(p_expected, 1e-4, 1.0 - 1e-4))
    q = float(np.clip(q_observed, 1e-4, 1.0 - 1e-4))
    kl = p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q))
    d_type = "Aligned"
    if kl >= threshold:
        if q > 0.6 and p < 0.45:
            d_type = "Lucky Guess / Fluke"
        elif q < 0.4 and p > 0.65:
            d_type = "Slip / Distraction"
        else:
            d_type = "Conceptual Conflict"
    return round(float(kl), 4), d_type, bool(kl >= threshold)

def generate_pedagogical_explanation(target_skill, skill_name, mastery, kl_val, d_type, top_attn, missing_prereqs):
    lines = [
        f"- **Target Concept:** [{int(target_skill)}] {skill_name} (Estimated Mastery: {round(mastery * 100, 1)}%).",
        f"- **Cognitive State:** {d_type} (KL Divergence = {kl_val})."
    ]
    if top_attn:
        lines.append(f"- **Primary Historical Influence (Attention):** '{top_attn['label']}' (Weight: {round(top_attn['weight'] * 100, 1)}%).")
    if missing_prereqs:
        req_txt = ", ".join([f"{m['skill_name']} ({round(m['mastery'] * 100, 1)}%)" for m in missing_prereqs])
        lines.append(f"- **Prerequisite Rule Triggered:** Missing foundational concepts detected: {req_txt}. Remediating these first minimizes failure risk.")
    else:
        lines.append("- **Prerequisite Rule Triggered:** All foundational prerequisites meet mastery threshold. Direct practice recommended.")
    return "\n".join(lines)
