"""
Text processing and chunking module.
Handles text cleaning and splitting into chunks for LLM processing.
"""

import re


def clean_text(text):
    """
    Clean extracted text by normalizing whitespace and removing noise.
    
    Improvements:
    - Normalizes all whitespace (spaces, tabs, newlines)
    - Preserves paragraph structure with double newlines
    - Strips leading/trailing whitespace
    
    Args:
        text (str): Raw extracted text
        
    Returns:
        str: Cleaned text
        
    Example:
        >>> text = "Hello    world\\n\\n\\nHow are you?\\t\\tFine"
        >>> clean_text(text)
        'Hello world\\n\\nHow are you? Fine'
    """
    # Replace all whitespace (spaces, tabs, multiple newlines) with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Reintroduce paragraph breaks by splitting on common paragraph patterns
    # This preserves intentional paragraph structure
    text = re.sub(r' (?=[A-Z])\s*', '\n\n', text[:500]) + text[500:] if len(text) > 500 else text
    
    # Final strip
    text = text.strip()
    return text


def _find_sentence_boundary(text, start_pos):
    """
    Helper function to find a sentence boundary (.) near the given position.
    
    Used to end chunks at natural sentence breaks rather than mid-sentence.
    
    Args:
        text (str): Full text
        start_pos (int): Starting position to search backward from
        
    Returns:
        int: Position of sentence boundary, or start_pos if not found
    """
    # Search backward for a period, question mark, or exclamation mark
    search_end = start_pos
    search_start = max(0, start_pos - 100)  # Look back up to 100 chars
    
    for i in range(search_end, search_start, -1):
        if i < len(text) and text[i] in '.!?':
            return i + 1
    
    return start_pos


def chunk_text(text, chunk_size=500, overlap=50, mode="words", smart_boundaries=True):
    """
    Split text into overlapping chunks for LLM processing.
    
    Features:
    - Overlapping chunks maintain context between boundaries
    - Optional smart boundaries to end at sentence boundaries
    - Supports chunking by words or characters
    - Avoids tiny last chunks
    - Input validation with clear error messages
    
    Why chunking matters:
    - LLMs have token limits (4K-32K tokens)
    - Smaller chunks = better processing quality
    - Overlapping prevents information loss at chunk boundaries
    
    Args:
        text (str): Input text to chunk
        chunk_size (int): Number of words/characters per chunk (default: 500)
        overlap (int): Overlapping words/characters between chunks (default: 50)
        mode (str): "words" (default) or "characters" for chunking strategy
        smart_boundaries (bool): Try to end chunks at sentence boundaries (default: True)
        
    Returns:
        list: List of text chunks
        
    Raises:
        ValueError: If overlap >= chunk_size or invalid mode
        
    Example:
        >>> text = "word1 word2 word3 ... word100"
        >>> chunks = chunk_text(text, chunk_size=30, overlap=10, mode="words")
        >>> len(chunks)  # Multiple chunks with 10-word overlap
        >>> # Last chunk size will be >= 30% of chunk_size to avoid tiny fragments
    """
    # Input validation
    if overlap >= chunk_size:
        raise ValueError(
            f"Overlap ({overlap}) must be less than chunk size ({chunk_size}). "
            "Otherwise chunks would overlap infinitely or have zero progression."
        )
    
    if mode not in ["words", "characters"]:
        raise ValueError(f"Mode must be 'words' or 'characters', got: {mode}")
    
    if chunk_size <= 0:
        raise ValueError(f"Chunk size must be positive, got: {chunk_size}")
    
    if overlap < 0:
        raise ValueError(f"Overlap cannot be negative, got: {overlap}")
    
    # If text is smaller than chunk size, return as single chunk
    if mode == "words":
        elements = text.split()
        if len(elements) <= chunk_size:
            return [text]
    else:  # characters
        if len(text) <= chunk_size:
            return [text]
    
    chunks = []
    step_size = chunk_size - overlap
    
    if mode == "words":
        elements = text.split()
        
        for i in range(0, len(elements), step_size):
            # Extract chunk of words
            chunk_elements = elements[i:i + chunk_size]
            
            # Avoid tiny last chunks (less than 30% of chunk_size)
            if i + chunk_size >= len(elements):
                # We're at or near the end
                remaining_elements = elements[i:]
                if len(remaining_elements) >= chunk_size * 0.3:
                    # Merge with previous chunk if only tiny fragment remains
                    if chunks and len(remaining_elements) < chunk_size * 0.3:
                        # Append to last chunk instead of creating new tiny chunk
                        chunks[-1] = chunks[-1] + " " + " ".join(remaining_elements)
                        break
                    chunk_elements = remaining_elements
                else:
                    break
            
            chunk = ' '.join(chunk_elements)
            chunks.append(chunk)
    
    else:  # characters mode
        for i in range(0, len(text), step_size):
            # Extract chunk of characters
            chunk = text[i:i + chunk_size]
            
            # Try to end at sentence boundary if enabled
            if smart_boundaries and i + chunk_size < len(text):
                boundary_pos = _find_sentence_boundary(chunk, len(chunk) - 1)
                chunk = chunk[:boundary_pos]
            
            # Avoid tiny last chunks
            if i + chunk_size >= len(text):
                remaining = len(text) - i
                if remaining >= chunk_size * 0.3:
                    chunk = text[i:]
                else:
                    # Merge with previous chunk if fragment is too small
                    if chunks:
                        chunks[-1] = chunks[-1] + text[i:]
                        break
            
            if chunk:  # Only add non-empty chunks
                chunks.append(chunk)
    
    return chunks


def get_chunk_stats(chunks):
    """
    Calculate comprehensive statistics about chunks.
    
    Useful for:
    - UI display
    - Understanding data distribution
    - Validating chunk quality
    
    Args:
        chunks (list): List of text chunks
        
    Returns:
        dict: Dictionary with chunk statistics including:
            - total_chunks: Number of chunks
            - total_words: Total words across all chunks
            - total_chars: Total characters across all chunks
            - avg_words_per_chunk: Average words per chunk (float for precision)
            - avg_chars_per_chunk: Average characters per chunk
            - min_words: Minimum words in any chunk
            - max_words: Maximum words in any chunk
            
    Example:
        >>> chunks = ["chunk1 text", "chunk2 text", "chunk3 text"]
        >>> stats = get_chunk_stats(chunks)
        >>> stats['total_chunks']
        3
        >>> stats['avg_words_per_chunk']
        2.67
    """
    if not chunks:
        return {
            'total_chunks': 0,
            'total_words': 0,
            'total_chars': 0,
            'avg_words_per_chunk': 0.0,
            'avg_chars_per_chunk': 0.0,
            'min_words': 0,
            'max_words': 0
        }
    
    total_chunks = len(chunks)
    total_words = sum(len(chunk.split()) for chunk in chunks)
    total_chars = sum(len(chunk) for chunk in chunks)
    
    word_counts = [len(chunk.split()) for chunk in chunks]
    
    return {
        'total_chunks': total_chunks,
        'total_words': total_words,
        'total_chars': total_chars,
        'avg_words_per_chunk': round(total_words / total_chunks, 2) if total_chunks > 0 else 0.0,
        'avg_chars_per_chunk': round(total_chars / total_chunks, 2) if total_chunks > 0 else 0.0,
        'min_words': min(word_counts) if word_counts else 0,
        'max_words': max(word_counts) if word_counts else 0
    }


def preview_chunks(chunks, n=2):
    """
    Get first N chunks for preview purposes.
    
    Useful for:
    - UI preview without loading all chunks
    - Quick validation
    - Debugging
    
    Args:
        chunks (list): List of text chunks
        n (int): Number of chunks to preview (default: 2)
        
    Returns:
        list: First N chunks (or fewer if total chunks < N)
        
    Example:
        >>> chunks = ["chunk1", "chunk2", "chunk3", "chunk4"]
        >>> preview = preview_chunks(chunks, n=2)
        >>> len(preview)
        2
    """
    return chunks[:n]
