import re
import string
from typing import List, Dict, Any


def _get_keywords(text: str) -> set:
    """Extract keywords from text by removing stopwords and punctuation."""
    # Basic stopwords list
    stopwords = {
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
        'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does',
        'did', 'will', 'would', 'could', 'should', 'may', 'might', 'must', 'can', 'shall',
        'what', 'when', 'where', 'why', 'how', 'who', 'which', 'that', 'this', 'these', 'those',
        'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them',
        'my', 'your', 'his', 'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs'
    }

    # Clean text
    text = text.lower()
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)

    # Split into words and filter
    words = text.split()
    keywords = {word for word in words if word not in stopwords and len(word) > 2}

    return keywords


def _calculate_relevance(question: str, answer: str, context: str) -> float:
    """Calculate relevance score based on keyword overlap with context.

    Note: Currently uses lexical overlap (exact word matching).
    Limitation: "run" ≠ "running", "AI" ≠ "artificial intelligence"
    Interview insight: Can be improved using embeddings for semantic similarity.
    """
    question_keywords = _get_keywords(question)
    answer_keywords = _get_keywords(answer)
    context_keywords = _get_keywords(context)

    # Calculate overlap scores
    question_overlap = len(question_keywords & context_keywords)
    answer_overlap = len(answer_keywords & context_keywords)

    # Normalize by question/answer length
    question_score = min(question_overlap / max(len(question_keywords), 1), 1.0)
    answer_score = min(answer_overlap / max(len(answer_keywords), 1), 1.0)

    # Combine scores (weighted towards question relevance)
    relevance_score = (0.6 * question_score) + (0.4 * answer_score)

    return relevance_score


def _calculate_completeness(answer: str, question: str = "") -> float:
    """Calculate completeness score based on answer length and content."""
    words = answer.split()

    # Length check
    if len(words) < 5:
        return 0.2  # Too short
    elif len(words) > 100:
        return 0.6  # Might be too verbose
    elif len(words) < 10:
        return 0.5  # Borderline
    else:
        base_score = 0.9  # Good length

    # Additional check: Does answer contain keywords from question?
    if question:
        question_keywords = _get_keywords(question)
        answer_keywords = _get_keywords(answer)
        keyword_overlap = len(answer_keywords & question_keywords)

        if keyword_overlap == 0:
            # Penalize if answer doesn't relate to question keywords
            base_score *= 0.7

    return base_score


def _calculate_clarity(question: str, answer: str) -> float:
    """Calculate clarity score based on structure and formatting."""
    clarity_score = 1.0

    # Check if answer ends with punctuation
    if not answer.strip().endswith(('.', '!', '?', ':')):
        clarity_score -= 0.3

    # Check question ends with question mark
    if not question.strip().endswith('?'):
        clarity_score -= 0.2

    # Check for all caps (might indicate shouting or poor formatting)
    if answer.isupper() and len(answer) > 10:
        clarity_score -= 0.3

    # Safer punctuation check - only penalize extreme cases
    punctuation_count = sum(1 for char in answer if char in '!?.,;:')
    if punctuation_count > len(answer.split()) * 0.8:  # Very high punctuation ratio
        clarity_score -= 0.2

    # Ensure minimum score
    return max(clarity_score, 0.1)


def evaluate_qa_pair(question: str, answer: str, context: str) -> Dict[str, float]:
    """
    Evaluate a single Q&A pair and return quality scores.

    Args:
        question: The question string
        answer: The answer string
        context: The context text from which Q&A was generated

    Returns:
        Dict with relevance, clarity, completeness, and final_score
    """
    # Early check for empty question/answer
    if not question.strip() or not answer.strip():
        return {
            "relevance": 0.0,
            "clarity": 0.0,
            "completeness": 0.0,
            "final_score": 0.0
        }

    relevance = _calculate_relevance(question, answer, context)
    completeness = _calculate_completeness(answer, question)  # Pass question for keyword check
    clarity = _calculate_clarity(question, answer)

    final_score = (relevance + clarity + completeness) / 3

    return {
        "relevance": round(relevance, 3),
        "clarity": round(clarity, 3),
        "completeness": round(completeness, 3),
        "final_score": round(final_score, 3)
    }


def get_quality_badge(score: float) -> str:
    """Get quality badge based on final score."""
    if score >= 0.75:
        return "High"
    elif score >= 0.5:
        return "Medium"
    else:
        return "Low"


def evaluate_dataset(qa_list: List[Dict[str, Any]], threshold: float = 0.5) -> Dict[str, Any]:
    """
    Evaluate all Q&A pairs in the dataset, filter low-quality ones, and return statistics.

    Args:
        qa_list: List of Q&A dictionaries with 'question', 'answer', 'context' keys
        threshold: Minimum final_score to keep Q&A (default: 0.5)

    Returns:
        Dict with filtered_qa_list, statistics, and top_qas
    """
    evaluated_qas = []

    for qa in qa_list:
        question = qa.get('question', '')
        answer = qa.get('answer', '')
        context = qa.get('context', '')

        scores = evaluate_qa_pair(question, answer, context)
        qa_with_scores = {**qa, **scores}
        qa_with_scores['quality_badge'] = get_quality_badge(scores['final_score'])

        # Add failure reason for rejected QAs
        if scores['final_score'] < threshold:
            reject_reasons = []
            if scores['relevance'] < 0.3:
                reject_reasons.append("low relevance")
            if scores['clarity'] < 0.3:
                reject_reasons.append("poor clarity")
            if scores['completeness'] < 0.3:
                reject_reasons.append("incomplete answer")
            if not question.strip() or not answer.strip():
                reject_reasons.append("empty content")
            qa_with_scores['reject_reason'] = "; ".join(reject_reasons) if reject_reasons else "below threshold"

        evaluated_qas.append(qa_with_scores)

    # Filter out low-quality QAs
    filtered_qas = [qa for qa in evaluated_qas if qa['final_score'] >= threshold]

    # Calculate statistics
    if evaluated_qas:
        total_evaluated = len(evaluated_qas)
        total_filtered = len(filtered_qas)
        avg_score = sum(qa['final_score'] for qa in evaluated_qas) / total_evaluated
        avg_relevance = sum(qa['relevance'] for qa in evaluated_qas) / total_evaluated
        avg_clarity = sum(qa['clarity'] for qa in evaluated_qas) / total_evaluated
        avg_completeness = sum(qa['completeness'] for qa in evaluated_qas) / total_evaluated

        # Quality distribution counts
        high_quality_count = sum(1 for qa in evaluated_qas if qa['final_score'] >= 0.75)
        medium_quality_count = sum(1 for qa in evaluated_qas if 0.5 <= qa['final_score'] < 0.75)
        low_quality_count = sum(1 for qa in evaluated_qas if qa['final_score'] < 0.5)

        # Get top 5 QAs by final score
        top_qas = sorted(evaluated_qas, key=lambda x: x['final_score'], reverse=True)[:5]
    else:
        total_evaluated = 0
        total_filtered = 0
        avg_score = 0.0
        avg_relevance = 0.0
        avg_clarity = 0.0
        avg_completeness = 0.0
        high_quality_count = 0
        medium_quality_count = 0
        low_quality_count = 0
        top_qas = []

    return {
        "filtered_qa_list": filtered_qas,
        "statistics": {
            "total_evaluated": total_evaluated,
            "total_filtered": total_filtered,
            "quality_retention_rate": round(total_filtered / max(total_evaluated, 1), 3),
            "average_score": round(avg_score, 3),
            "average_relevance": round(avg_relevance, 3),
            "average_clarity": round(avg_clarity, 3),
            "average_completeness": round(avg_completeness, 3),
            "high_quality_count": high_quality_count,
            "medium_quality_count": medium_quality_count,
            "low_quality_count": low_quality_count,
            "quality_distribution": {
                "high": high_quality_count,
                "medium": medium_quality_count,
                "low": low_quality_count
            }
        },
        "top_qas": top_qas
    }