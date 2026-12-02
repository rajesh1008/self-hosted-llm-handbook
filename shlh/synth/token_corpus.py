"""Synthetic text for Chapter 7's toy tokenisers, and published tokenizer facts used in the arithmetic.

The corpus lines are invented, Saffron-style notice and invoice wording (synthetic, CC BY 4.0).
PUBLISHED_* values are copied from the sources named beside them and recorded in the source register.
"""

ENGLISH = [
    "Please reply to the tax notice within 15 days.",
    "The income tax department has sent you a notice.",
    "This notice is issued under section 143 of the Act.",
    "A difference was found in your return for the year.",
    "Please pay the outstanding amount before the due date.",
    "Invoice number 4471 dated 12 October 2026.",
    "Total amount payable including tax.",
    "The invoice total does not match the purchase order.",
    "Please send the corrected invoice to the accounts team.",
    "The notice asks for documents supporting the deduction.",
    "Reply to the notice and attach the payment receipt.",
    "The tax amount on the invoice is wrong.",
    "Your return has been processed and a refund is due.",
    "The department will send a reminder after the due date.",
    "Please check the amount and the date on the notice.",
]

HINDI = [
    "आयकर विभाग ने आपको नोटिस भेजा है।",
    "कृपया पंद्रह दिनों के भीतर उत्तर दें।",
    "बकाया राशि का भुगतान नियत तारीख से पहले करें।",
    "यह नोटिस अधिनियम की धारा 143 के तहत जारी किया गया है।",
    "आपके रिटर्न में अंतर पाया गया है।",
    "कृपया नोटिस का उत्तर दें और भुगतान की रसीद संलग्न करें।",
    "चालान की कुल राशि खरीद आदेश से मेल नहीं खाती।",
    "आपका रिटर्न संसाधित हो गया है और धनवापसी देय है।",
]

MARATHI_TEST = "कृपया 15 दिवसांत कर नोटिशीला उत्तर द्या."      # not in any training corpus

TEST_EN = "Please reply to the tax notice within 15 days."
TEST_HI = "कृपया 15 दिनों के भीतर कर नोटिस का उत्तर दें।"
AMOUNTS = ["Rs 1,24,500.00", "Rs 124,500.00", "2026", "27KQPRT4821M1Z8"]

# Corpus weights: each line repeated so that merges reflect a realistic skew towards frequent phrases.
REPEAT = 4

# Fertility (tokens per word, lower is better), Table 3 of Rana et al., "MUTANT: A Recipe for Multilingual
# Tokenizer Design", arXiv 2511.03237v2 (S-0086). Measured on the paper's own evaluation set, line level,
# aggregated per language. GPT-OSS there uses the o200k_harmony encoding.
PUBLISHED_FERTILITY = {
    "Gemma-3":      {"English": 1.39, "Hindi": 1.47, "Marathi": 2.03, "Tamil": 2.50, "Bengali": 1.69},
    "GPT-OSS":      {"English": 1.33, "Hindi": 1.72, "Marathi": 2.61, "Tamil": 3.18, "Bengali": 2.41},
    "LLaMA-4":      {"English": 1.34, "Hindi": 1.83, "Marathi": 2.79, "Tamil": 5.87, "Bengali": 2.93},
    "Sarvam (2B)":  {"English": 1.66, "Hindi": 1.53, "Marathi": 1.94, "Tamil": 2.49, "Bengali": 1.91},
    "Sutra":        {"English": 1.17, "Hindi": 1.62, "Marathi": 2.18, "Tamil": 2.58, "Bengali": 2.07},
    "MUTANT-Indic": {"English": 1.12, "Hindi": 1.23, "Marathi": 1.63, "Tamil": 2.12, "Bengali": 1.74},
}

# Vocabulary and width from config.json files opened 28 Nov 2026 (S-0080 to S-0083).
PUBLISHED_CONFIGS = {
    "gpt-oss-120b":       {"vocab": 201088, "d": 2880, "layers": 36, "tied": False, "source": "S-0080"},
    "Gemma 4 31B":        {"vocab": 262144, "d": 5376, "layers": 60, "tied": True, "source": "S-0081"},
    "Qwen3.5-397B-A17B":  {"vocab": 248320, "d": 4096, "layers": 60, "tied": False, "source": "S-0082"},
    "Sarvam-105B":        {"vocab": 262144, "d": 4096, "layers": 32, "tied": False, "source": "S-0083"},
}

# o200k_harmony special tokens (tiktoken openai_public.py, S-0078); the config's eos_token_id is 200002.
HARMONY_IDS = {"<|startoftext|>": 199998, "<|endoftext|>": 199999, "<|return|>": 200002, "<|constrain|>": 200003,
               "<|channel|>": 200005, "<|start|>": 200006, "<|end|>": 200007, "<|message|>": 200008,
               "<|call|>": 200012}

# Saffron Ledger case assumption (Chapter 7, synthetic): share of words in tax-notice text by language.
NOTICE_LANGUAGE_MIX = {"English": 0.70, "Hindi": 0.20, "Marathi": 0.10}
