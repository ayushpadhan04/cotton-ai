"""Disease information and recommended actions shown in the interface.

IMPORTANT: the public Kaggle cotton dataset only separates *diseased* from *fresh*
(leaf / whole plant). It does not label the pathogen, so the advice below is general
for cotton foliar diseases. If you train on a dataset with named diseases
(e.g. bacterial blight, leaf curl, Alternaria), add one entry per class in ADVICE_BY_KEYWORD.
"""

DISEASED = {
    "status": "diseased",
    "title": "Disease symptoms detected",
    "summary": ("The leaf shows pale, yellow or brown patches that are not normal healthy green tissue. "
                "Common causes on cotton leaves include bacterial blight, Alternaria / Cercospora leaf spots, "
                "grey mildew and leaf curl virus (spread by whiteflies)."),
    "immediate": [
        "Check 10-20 plants across the field, looking at both sides of the leaves, to see how widespread it is.",
        "Remove and destroy badly affected leaves or plants; do not leave them in the field.",
        "Avoid working in the field when plants are wet, and clean tools and hands after handling infected plants.",
        "Take clear photos and show them to your local Krishi Vigyan Kendra (KVK) or agriculture officer to confirm the exact disease.",
    ],
    "treatment": [
        "Bacterial or fungal leaf spots: copper-based bactericide/fungicide is commonly recommended - use only the product and dose approved by your agriculture department, as per the label.",
        "Whitefly / sucking pests (leaf curl): neem-based spray (e.g. neem seed kernel extract) and yellow sticky traps; use a recommended insecticide only if pest levels cross the threshold.",
        "Bio-control options such as Pseudomonas fluorescens or Trichoderma can support disease management.",
        "Rotate between different fungicide/insecticide groups, wear protective clothing, and observe the waiting period before harvest.",
    ],
    "prevention": [
        "Use certified seed and tolerant / resistant varieties recommended for your area.",
        "Practise crop rotation and remove crop residues and weeds after harvest.",
        "Keep proper plant spacing, avoid overhead or late-evening irrigation, and drain standing water.",
        "Apply balanced fertiliser - too much nitrogen makes plants softer and more disease-prone.",
        "Scout weekly, especially after rain or humid weather.",
    ],
}

FRESH = {
    "status": "healthy",
    "title": "Healthy - no disease detected",
    "summary": "The leaf colour and texture look normal. No significant diseased area was found.",
    "immediate": ["No treatment is needed."],
    "treatment": [],
    "prevention": [
        "Keep scouting the field once a week - early symptoms are easiest to control.",
        "Maintain balanced nutrition and avoid water stress or waterlogging.",
        "Keep field and tools clean; remove weeds that host pests and diseases.",
        "Check the undersides of leaves for whiteflies, aphids and jassids.",
    ],
}

DISCLAIMER = ("This result is an AI-based screening aid, not a laboratory diagnosis. "
              "Confirm with an agriculture expert before applying any chemical.")


def get_advice(class_name: str) -> dict:
    return DISEASED if "diseased" in class_name.lower() else FRESH
