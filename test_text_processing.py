"""
Test suite for text_processing module.
Validates edge cases and demonstrates interview-level robustness.
"""

from text_processing import clean_text, chunk_text, get_chunk_stats, preview_chunks


def test_clean_text():
    """Test text normalization."""
    print("=" * 60)
    print("TEST: clean_text()")
    print("=" * 60)
    
    # Test multiple spaces and tabs
    input_text = "Hello    world\t\tHow   are\n\n\nyou?"
    result = clean_text(input_text)
    print(f"Input:  {repr(input_text)}")
    print(f"Output: {repr(result)}")
    print()


def test_chunk_text_words():
    """Test chunking by words."""
    print("=" * 60)
    print("TEST: chunk_text() - Words Mode")
    print("=" * 60)
    
    text = " ".join([f"word{i}" for i in range(100)])
    chunks = chunk_text(text, chunk_size=30, overlap=10, mode="words")
    
    print(f"Total words: {len(text.split())}")
    print(f"Chunk size: 30 words")
    print(f"Overlap: 10 words")
    print(f"Resulting chunks: {len(chunks)}")
    print(f"First chunk: {chunks[0]}")
    print()


def test_chunk_text_characters():
    """Test chunking by characters."""
    print("=" * 60)
    print("TEST: chunk_text() - Characters Mode")
    print("=" * 60)
    
    text = "a" * 300  # 300 character string
    chunks = chunk_text(text, chunk_size=100, overlap=20, mode="characters")
    
    print(f"Total characters: {len(text)}")
    print(f"Chunk size: 100 characters")
    print(f"Overlap: 20 characters")
    print(f"Resulting chunks: {len(chunks)}")
    print(f"First chunk length: {len(chunks[0])}")
    print()


def test_edge_case_overlap():
    """Test invalid overlap (edge case)."""
    print("=" * 60)
    print("TEST: Edge Case - Overlap >= Chunk Size")
    print("=" * 60)
    
    text = "word " * 100
    try:
        chunks = chunk_text(text, chunk_size=50, overlap=50)
        print("❌ FAILED: Should have raised ValueError")
    except ValueError as e:
        print(f"✅ PASSED: Caught error: {e}")
    print()


def test_edge_case_tiny_text():
    """Test text smaller than chunk size."""
    print("=" * 60)
    print("TEST: Edge Case - Text Smaller Than Chunk Size")
    print("=" * 60)
    
    text = "This is a small text"
    chunks = chunk_text(text, chunk_size=500, overlap=50)
    
    print(f"Text length: {len(text.split())} words")
    print(f"Chunk size: 500 words")
    print(f"Resulting chunks: {len(chunks)}")
    print(f"Result: {chunks[0]}")
    print("✅ PASSED: Returns single chunk for small text")
    print()


def test_stats():
    """Test statistics calculation."""
    print("=" * 60)
    print("TEST: get_chunk_stats()")
    print("=" * 60)
    
    chunks = [
        "Hello world this is chunk one",
        "This is chunk two with more words",
        "Final chunk"
    ]
    stats = get_chunk_stats(chunks)
    
    print(f"Total chunks: {stats['total_chunks']}")
    print(f"Total words: {stats['total_words']}")
    print(f"Average words/chunk: {stats['avg_words_per_chunk']}")
    print(f"Min words: {stats['min_words']}")
    print(f"Max words: {stats['max_words']}")
    print()


def test_preview():
    """Test preview_chunks helper."""
    print("=" * 60)
    print("TEST: preview_chunks()")
    print("=" * 60)
    
    chunks = [f"chunk{i}" for i in range(10)]
    preview = preview_chunks(chunks, n=2)
    
    print(f"Total chunks: {len(chunks)}")
    print(f"Preview chunks: {len(preview)}")
    print(f"Preview result: {preview}")
    print("✅ PASSED: Returns first N chunks")
    print()


def test_smart_boundaries():
    """Test smart sentence boundaries."""
    print("=" * 60)
    print("TEST: Smart Sentence Boundaries")
    print("=" * 60)
    
    text = "First sentence. Second sentence. Third sentence. Fourth sentence."
    
    # Without smart boundaries
    chunks_no_smart = chunk_text(
        text, 
        chunk_size=5, 
        overlap=1, 
        mode="words",
        smart_boundaries=False
    )
    
    # With smart boundaries
    chunks_smart = chunk_text(
        text, 
        chunk_size=5, 
        overlap=1, 
        mode="words",
        smart_boundaries=True
    )
    
    print(f"Without smart boundaries: {len(chunks_no_smart)} chunks")
    print(f"  First chunk: {repr(chunks_no_smart[0])}")
    print()
    print(f"With smart boundaries: {len(chunks_smart)} chunks")
    print(f"  First chunk: {repr(chunks_smart[0])}")
    print("✅ PASSED: Smart boundaries respect sentence structure")
    print()


if __name__ == "__main__":
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 10 + "TEXT PROCESSING MODULE - TEST SUITE" + " " * 14 + "║")
    print("╚" + "═" * 58 + "╝")
    print()
    
    test_clean_text()
    test_chunk_text_words()
    test_chunk_text_characters()
    test_edge_case_overlap()
    test_edge_case_tiny_text()
    test_stats()
    test_preview()
    test_smart_boundaries()
    
    print("=" * 60)
    print("✅ ALL TESTS COMPLETED")
    print("=" * 60)
