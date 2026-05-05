# LLM Dataset Builder

A Streamlit application for uploading, processing, and chunking .txt and .pdf files for AI dataset creation.

## Features

- 📤 Upload .txt and .pdf files
- 🧹 Clean and normalize text content
- ✂️ Split documents into overlapping chunks (with configurable size & overlap)
- 🧠 Generate structured Q&A pairs from text chunks using OpenAI
- 📊 Evaluate Q&A quality with rule-based scoring (relevance, clarity, completeness)
- 🏆 Filter and download high-quality Q&A pairs only
- � Interactive results table with sorting and filtering
- 📈 View quality metrics and top-performing Q&As
- 📥 Download original text, chunk JSON, or Q&A JSON/CSV
- 🎨 Clean, user-friendly interface with unified pipeline

## Project Structure

```
LLMDatasetBuilder/
├── app.py                 # Main Streamlit application
├── file_handlers.py       # File processing (upload, extract text)
├── text_processing.py     # Text cleaning and chunking
├── qa_generator.py        # Q&A generation using OpenAI
├── evaluation.py          # Q&A quality evaluation and filtering
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

Then:
1. Open your browser (usually http://localhost:8501)
2. Upload a .txt or .pdf file from the sidebar
3. **Adjust chunking settings:**
   - **Chunk Size**: Words or characters per chunk (100-1000, default: 500)
   - **Overlap**: Words or characters shared between chunks (0-200, default: 50)
   - **Chunking Strategy**: Choose words or characters
   - **Smart Sentence Boundaries**: Keep chunks aligned to sentences
4. Generate Q&A pairs for the first selected chunks
5. **Evaluate Q&A quality** with automated scoring (relevance, clarity, completeness)
6. **Adjust quality threshold** (0.0-1.0) to control filtering strictness
7. **Filter and download** only high-quality Q&A pairs
8. View quality metrics, distribution, top-performing Q&As, and rejection reasons
9. Download original text, chunk JSON, or Q&A JSON

> Note: Set `OPENAI_API_KEY` in your environment before generating Q&A pairs.

## Unified Pipeline Flow

The app follows a streamlined 4-step process:

1. **📤 Upload & Clean**: Process .txt/.pdf files and normalize text
2. **✂️ Chunk**: Split text into overlapping chunks with smart boundaries
3. **🧠 Generate Q&A**: Use OpenAI to create question-answer pairs from chunks
4. **📊 Evaluate & Export**: Score quality, filter results, and export datasets

**One-Click Generation**: The "🎯 Generate Dataset" button runs the entire pipeline automatically with progress indicators and error handling.

## Key Concepts

### Why Chunking? 🎯
- **Token Limits**: LLMs have context windows (e.g., 4K, 8K tokens)
- **Better Processing**: Smaller chunks = better quality output
- **Maintains Context**: Overlapping chunks prevent information loss between boundaries
- **Production Ready**: Handles edge cases (tiny chunks, sentence boundaries, etc.)

### Chunking Strategies

**By Words (Recommended)**
- More intuitive and predictable
- Better for NLP tasks
- Default strategy
- Example: 500 words/chunk with 50-word overlap

**By Characters**
- Better preserves formatting
- Useful for structured documents (code, tables, etc.)
- More granular control

### Smart Boundaries
- Tries to end chunks at sentence boundaries (.)
- Prevents cutting sentences in half
- Results in more coherent chunks for LLM processing
- Optional feature (can be disabled)

### Avoiding Tiny Chunks
- Last chunk must be ≥ 30% of chunk_size
- If final fragment is too small, it's merged with the previous chunk
- Prevents poor quality from underfilled chunks

### How It Works

**Example with Smart Chunking:**
```
Input: "Hello world. This is great. Processing data. Perfect results."
Chunk Size: 3 words, Overlap: 1 word, Smart Boundaries: ON

Chunk 1: "Hello world. This" (ends at sentence boundary)
Chunk 2: "This is great." (includes overlap word "This")
Chunk 3: "Processing data. Perfect results." (ends at sentence boundary)
```

Compare with simple chunking:
```
Without Smart Boundaries:
Chunk 1: "Hello world. This"
Chunk 2: "is great. Processing"
Chunk 3: "data. Perfect result"
```

See the difference? Smart boundaries produce better chunks! 🎯

## Modules

### `file_handlers.py`
- **`read_text_file(file_bytes)`** - Extract text from .txt files with encoding fallback
- **`read_pdf_file(file_bytes)`** - Extract text from .pdf files with None-value handling
- **`process_uploaded_file()`** - Route files to appropriate handler with validation

### `text_processing.py` ⭐ Interview-Level Implementation

#### `clean_text(text)`
Normalizes text by:
- Replacing all whitespace (spaces, tabs, newlines) with single space
- Removing noise while preserving structure
- Stripping leading/trailing whitespace
- Input: raw text | Output: cleaned text

#### `chunk_text(text, chunk_size=500, overlap=50, mode="words", smart_boundaries=True)`
Advanced text chunking with:
- **Two strategies**: "words" (default) or "characters"
- **Smart boundaries**: Optional sentence-aware boundaries (ends at `.!?`)
- **Tiny chunk handling**: Merges fragments <30% of chunk_size
- **Input validation**: Clear error messages for invalid parameters
- **Interview points**:
  - Solves token limit problem: "Splits large docs into LLM-friendly chunks"
  - Context preservation: "Overlapping chunks maintain semantic continuity"
  - Production ready: "Handles edge cases like tiny fragments and sentence boundaries"

### `qa_generator.py`
- **`generate_qa_pairs(chunk)`** - Converts a text chunk into structured Q&A using OpenAI
- Uses a prompt that:
  - asks for 2-3 grounded question-answer pairs
  - requires answers to be based only on the provided chunk
  - returns a JSON array with `question` and `answer`
- Includes robust error handling for invalid or extra-formatted LLM responses
- Supports OpenAI or Azure OpenAI configuration via environment variables

**Environment variables**:
- `OPENAI_API_KEY` (required)
- `OPENAI_API_TYPE=azure` (optional for Azure OpenAI)
- `OPENAI_API_BASE`, `OPENAI_API_VERSION`, `OPENAI_DEPLOYMENT_NAME` (required for Azure)

### `evaluation.py` ⭐ Quality Assurance Module

#### `evaluate_qa_pair(question, answer, context)` → dict
Evaluates individual Q&A pair quality with rule-based scoring:
- **Relevance (0-1)**: Keyword overlap between question/answer and context (lexical matching)
- **Clarity (0-1)**: Sentence structure, punctuation, formatting checks
- **Completeness (0-1)**: Answer length and keyword alignment with question
- **Final Score**: Average of the three metrics
- **Edge Case Handling**: Returns 0.0 scores for empty question/answer
- **Return**: `{"relevance": 0.8, "clarity": 0.7, "completeness": 0.9, "final_score": 0.8}`

**Interview Insights:**
- **Limitation**: Uses lexical overlap ("run" ≠ "running", "AI" ≠ "artificial intelligence")
- **Future Improvement**: Could use embeddings for semantic similarity
- **Why Rule-Based**: Lightweight, fast, no extra API costs, transparent logic

#### `evaluate_dataset(qa_list, threshold=0.5)` → dict
Evaluates entire Q&A dataset with advanced features:
- **Configurable Threshold**: Customize quality cutoff (default: 0.5)
- **Smart Filtering**: Removes Q&As below threshold
- **Failure Reasons**: Detailed rejection explanations ("low relevance", "empty content", etc.)
- **Quality Distribution**: Counts for High (≥0.75), Medium (0.5-0.75), Low (<0.5)
- **Statistics**: Comprehensive metrics including retention rates
- **Top Q&As**: Best performing pairs for review

**Advanced Features:**
- **Rejection Analysis**: Understand why Q&As were filtered out
- **Quality Badges**: Visual quality indicators
- **Production Ready**: Handles edge cases and provides actionable insights

**Parameters:**
- `chunk_size`: Words/characters per chunk (default: 500)
- `overlap`: Overlapping words/characters (default: 50)
- `mode`: "words" or "characters" (default: "words")
- `smart_boundaries`: End at sentence boundaries (default: True)

**Raises:** ValueError with clear messages for invalid inputs

#### `get_chunk_stats(chunks)`
Comprehensive statistics including:
- `total_chunks`: Number of chunks
- `total_words`: Total words across all chunks
- `total_chars`: Total characters
- `avg_words_per_chunk`: Float average (precision)
- `avg_chars_per_chunk`: Float average
- `min_words`: Smallest chunk (words)
- `max_words`: Largest chunk (words)

#### `preview_chunks(chunks, n=2)`
Helper function to:
- Get first N chunks without loading all
- Useful for UI previews
- Prevents performance issues with large chunk lists

#### `_find_sentence_boundary(text, start_pos)` (Internal)
Helper to find `.!?` boundary for smart chunking
- Searches backward from position
- Ensures coherent chunk endings
- Returns closest sentence boundary or original position

## Error Handling

The app handles:
- Unsupported file types
- Encoding issues in text files
- Corrupted PDF files
- Empty files
- Overlap validation (must be < chunk_size)
- File size limits (max 5MB)
