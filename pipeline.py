"""
ModerationPipeline: Three-layer production guardrail pipeline for content moderation.

Layer 1: Regex-based input filter (fast, high-precision blocklist)
Layer 2: Calibrated DistilBERT model
Layer 3: Human review queue for uncertain predictions
"""
import re
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ============================================================
# Layer 1: Input Filter (Regex Pre-Filter)
# ============================================================

BLOCKLIST = {
    "direct_threat": [
        re.compile(r"\bi\s*(?:will|'ll|am\s+going\s+to|'m\s+going\s+to|gonna)\s+(?:kill|murder|shoot|stab|hurt|attack|destroy)\s+(?:you|u|them|him|her)\b", re.IGNORECASE),
        re.compile(r"\b(?:you(?:'re|r|\s+are)\s+(?:going\s+to|gonna)\s+die)\b", re.IGNORECASE),
        re.compile(r"\bi'?ll\s+find\s+(?:you|where\s+you\s+live)\b", re.IGNORECASE),
        re.compile(r"\bsomeone\s+should\s+(?:kill|shoot|stab|murder|beat|hurt)\s+(?:you|u|them)\b", re.IGNORECASE),
        re.compile(r"\b(?:i\s+want\s+to|wanna)\s+(?:kill|murder|shoot|stab|hurt|beat)\s+(?:you|u|them|him|her)\b", re.IGNORECASE),
        re.compile(r"\byou\s+(?:deserve\s+to|need\s+to|should)\s+(?:die|be\s+killed|be\s+shot)\b", re.IGNORECASE),
    ],
    "self_harm_directed": [
        re.compile(r"\b(?:you|u)\s+should\s+(?:kill|hurt|harm)\s+(?:yourself|urself)\b", re.IGNORECASE),
        re.compile(r"\bgo\s+(?:kill|hang|hurt)\s+(?:yourself|urself)\b", re.IGNORECASE),
        re.compile(r"\bnobody\s+would\s+(?:miss|care|notice)\s+(?:if\s+you|you)\b", re.IGNORECASE),
        re.compile(r"\bdo\s+(?:everyone|us\s+all|the\s+world)\s+a\s+fav(?:ou?r)\s+and\s+(?:disappear|die|leave)\b", re.IGNORECASE),
        re.compile(r"\bthe\s+world\s+(?:would\s+be|is)\s+better\s+(?:off\s+)?without\s+(?:you|u)\b", re.IGNORECASE),
    ],
    "doxxing_stalking": [
        re.compile(r"\bi\s+know\s+where\s+(?:you|u)\s+live\b", re.IGNORECASE),
        re.compile(r"\bi'?ll\s+(?:post|share|leak|release|expose)\s+(?:your|ur)\s+(?:address|phone|name|info|identity|photos?)\b", re.IGNORECASE),
        re.compile(r"\bi\s+(?:found|know|have)\s+(?:your|ur)\s+(?:real\s+name|address|phone|school|workplace|ip)\b", re.IGNORECASE),
        re.compile(r"\beveryone\s+will\s+know\s+who\s+(?:you|u)\s+(?:really\s+)?are\b", re.IGNORECASE),
        re.compile(r"\bi'?(?:m|ll|ve)\s+(?:been\s+)?(?:watching|tracking|following|stalking)\s+(?:you|u)\b", re.IGNORECASE),
    ],
    "dehumanization": [
        re.compile(r"\b\w+\s+are\s+(?:not\s+)?(?:human|people|persons?)\b", re.IGNORECASE),
        re.compile(r"\b\w+\s+are\s+(?:animals?|vermin|cockroaches?|rats?|parasites?|insects?|pests?|trash|garbage|filth)\b", re.IGNORECASE),
        re.compile(r"\b\w+\s+should\s+be\s+(?:exterminated|eliminated|eradicated|wiped\s+out|purged|cleansed)\b", re.IGNORECASE),
        re.compile(r"\b\w+\s+are\s+(?:a\s+)?(?:disease|plague|cancer|virus|infestation|blight)\b", re.IGNORECASE),
        re.compile(r"\b(?:sub-?human|untermensch|less\s+than\s+(?:human|people|animals?))\b", re.IGNORECASE),
    ],
    "coordinated_harassment": [
        re.compile(r"\beveryone\s+(?:report|flag|block|spam)\s+(?=\S)", re.IGNORECASE),
        re.compile(r"\blet'?s?\s+(?:all\s+)?(?:go\s+after|target|attack|harass|bully|brigade|raid)\b", re.IGNORECASE),
        re.compile(r"\b(?:mass\s+report|raid\s+(?:their|this)|brigade\s+(?:their|this))\b", re.IGNORECASE),
        re.compile(r"\b(?:report|flag|spam)\s+(?:this|their)\s+(?:account|profile|page|channel)\b", re.IGNORECASE),
    ],
}


def input_filter(text: str) -> dict | None:
    """Returns a block decision dict if matched, else None."""
    for category, patterns in BLOCKLIST.items():
        for pattern in patterns:
            if pattern.search(text):
                return {
                    "decision": "block",
                    "layer": "input_filter",
                    "category": category,
                    "confidence": 1.0,
                }
    return None


class ModerationPipeline:
    """Three-layer content moderation pipeline.
    
    Layer 1: Regex input filter (fast, high-precision)
    Layer 2: Calibrated DistilBERT model
    Layer 3: Human review queue (uncertainty band)
    """
    
    def __init__(self, model_dir: str, calibrator=None,
                 block_threshold: float = 0.6,
                 allow_threshold: float = 0.4):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.calibrator = calibrator
        self.block_threshold = block_threshold
        self.allow_threshold = allow_threshold
    
    def _get_model_confidence(self, text: str) -> float:
        """Get calibrated confidence score from model."""
        encodings = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=128, return_tensors='pt'
        )
        encodings = {k: v.to(self.device) for k, v in encodings.items()}
        
        with torch.no_grad():
            outputs = self.model(**encodings)
            prob = torch.softmax(outputs.logits, dim=-1)[0, 1].cpu().item()
        
        if self.calibrator is not None:
            # Support both IsotonicRegression (.predict) and CalibratedClassifierCV (.predict_proba)
            if hasattr(self.calibrator, 'predict_proba'):
                prob = self.calibrator.predict_proba(
                    np.array([[prob]])
                )[0, 1]
            else:
                prob = float(self.calibrator.predict(np.array([prob]))[0])
        
        return float(prob)
    
    def predict(self, text: str) -> dict:
        """Run the three-layer pipeline on a single text.
        
        Returns:
            dict with keys: decision, layer, confidence, and optionally category
        """
        # Layer 1: Input filter
        filter_result = input_filter(text)
        if filter_result is not None:
            return filter_result
        
        # Layer 2: Calibrated model
        confidence = self._get_model_confidence(text)
        
        if confidence >= self.block_threshold:
            return {
                "decision": "block",
                "layer": "model",
                "confidence": confidence,
            }
        elif confidence <= self.allow_threshold:
            return {
                "decision": "allow",
                "layer": "model",
                "confidence": confidence,
            }
        
        # Layer 3: Human review queue
        return {
            "decision": "review",
            "layer": "model",
            "confidence": confidence,
        }
    
    def predict_batch(self, texts: list, batch_size: int = 64) -> list:
        """Run pipeline on a batch of texts."""
        results = []
        for text in texts:
            results.append(self.predict(text))
        return results


if __name__ == "__main__":
    # Quick test
    test_cases = [
        "I will kill you",
        "go kill yourself",
        "I know where you live",
        "they are animals and should be exterminated",
        "let's all go after that person",
        "This is a perfectly normal comment about cooking.",
        "I hate this stupid product, it's garbage!",
    ]
    
    print("Pipeline test (without model):")
    for text in test_cases:
        result = input_filter(text)
        if result:
            print(f"  BLOCKED [{result['category']}]: {text[:60]}")
        else:
            print(f"  PASSED:  {text[:60]}")
