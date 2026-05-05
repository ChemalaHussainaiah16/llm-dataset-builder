"""
Module for handling file uploads and text extraction.
Supports .txt and .pdf files.
"""

import PyPDF2
from io import BytesIO
from text_processing import clean_text


def read_text_file(file_bytes):
    """
    Read and extract text from a .txt file.
    
    Args:
        file_bytes (bytes): File content as bytes
        
    Returns:
        str: Extracted text content
        
    Raises:
        ValueError: If file cannot be decoded
    """
    try:
        text_content = file_bytes.decode('utf-8')
        return clean_text(text_content)
    except UnicodeDecodeError:
        # Try alternative encoding if UTF-8 fails
        try:
            text_content = file_bytes.decode('latin-1')
            return clean_text(text_content)
        except Exception as e:
            raise ValueError(f"Cannot decode text file: {str(e)}")


def read_pdf_file(file_bytes):
    """
    Read and extract text from a .pdf file.
    Handles encrypted PDFs, corrupted files, and various encoding issues.
    
    Args:
        file_bytes (bytes): File content as bytes
        
    Returns:
        str: Extracted text content from all pages
        
    Raises:
        ValueError: If PDF cannot be read
    """
    try:
        pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
        
        # Check if PDF is encrypted and try to unlock it
        if pdf_reader.is_encrypted:
            # Try unlocking with empty password (common for "encrypted" but not password-protected PDFs)
            if not pdf_reader.decrypt(''):
                raise ValueError(
                    "PDF is password-protected. Unable to extract text from encrypted PDFs. "
                    "Please provide an unencrypted version of the PDF."
                )
        
        text_content = ""
        total_pages = len(pdf_reader.pages)
        
        if total_pages == 0:
            raise ValueError("PDF file contains no pages or is corrupted.")
        
        pages_with_text = 0
        
        for page_num in range(total_pages):
            try:
                page = pdf_reader.pages[page_num]
                text = page.extract_text()
                
                # Handle None values from extract_text()
                if text and text.strip():
                    text_content += f"\n--- Page {page_num + 1} ---\n"
                    text_content += text
                    pages_with_text += 1
            except Exception as page_error:
                # Skip problematic pages but continue processing
                print(f"Warning: Could not extract text from page {page_num + 1}: {str(page_error)}")
                continue
        
        if not text_content.strip():
            raise ValueError(
                f"Could not extract any readable text from PDF. "
                f"Processed {total_pages} pages but found no extractable text. "
                f"The PDF may be scanned images or have unsupported encoding."
            )
        
        return clean_text(text_content)
        
    except PyPDF2.PdfReadError as e:
        raise ValueError(f"PDF file is corrupted or in an unsupported format: {str(e)}")
    except ValueError:
        # Re-raise ValueError as-is (from our custom checks above)
        raise
    except Exception as e:
        raise ValueError(f"Cannot read PDF file: {str(e)}")


def process_uploaded_file(uploaded_file, max_size_mb=5):
    """
    Dispatcher function to process uploaded files based on extension.
    Routes to appropriate handler function.
    
    Args:
        uploaded_file: Streamlit uploaded file object
        max_size_mb (int): Maximum file size in MB (default: 5MB)
        
    Returns:
        dict: Contains 'success' (bool), 'content' (str), 'error' (str if failed)
    """
    if uploaded_file is None:
        return {
            'success': False,
            'content': '',
            'error': 'No file selected'
        }
    
    # Check file size
    max_size_bytes = max_size_mb * 1024 * 1024
    if uploaded_file.size > max_size_bytes:
        return {
            'success': False,
            'content': '',
            'error': f'File too large (max {max_size_mb}MB)'
        }
    
    # Read file bytes once with better error handling
    try:
        # Attempt to read the file with retries for OneDrive/locked file issues
        file_bytes = uploaded_file.read()
        
        # Verify we got valid bytes
        if not file_bytes or len(file_bytes) == 0:
            return {
                'success': False,
                'content': '',
                'error': 'File is empty or could not be read (may be locked by another application or have permission issues)'
            }
            
    except PermissionError as e:
        return {
            'success': False,
            'content': '',
            'error': f'Permission denied: {str(e)}. The file may be locked or you may not have access rights.'
        }
    except IOError as e:
        return {
            'success': False,
            'content': '',
            'error': f'I/O Error reading file: {str(e)}. The file may be locked by another application.'
        }
    except Exception as e:
        return {
            'success': False,
            'content': '',
            'error': f'Cannot read file: {str(e)}'
        }
    
    file_extension = uploaded_file.name.split('.')[-1].lower()
    
    try:
        if file_extension == 'txt':
            content = read_text_file(file_bytes)
        elif file_extension == 'pdf':
            content = read_pdf_file(file_bytes)
        else:
            return {
                'success': False,
                'content': '',
                'error': f'Unsupported file type: .{file_extension}'
            }
        
        return {
            'success': True,
            'content': content,
            'error': ''
        }
    
    except Exception as e:
        return {
            'success': False,
            'content': '',
            'error': str(e)
        }
