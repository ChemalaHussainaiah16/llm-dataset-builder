"""
LLM Dataset Builder - Streamlit Application
File upload feature for processing .txt and .pdf files with advanced chunking
"""

import streamlit as st
import json
import pandas as pd
import os
from dotenv import load_dotenv

# Load environment variables from .env file located next to app.py
env_path = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(env_path)

from file_handlers import process_uploaded_file
from qa_generator import generate_qa_pairs
from text_processing import chunk_text, get_chunk_stats, preview_chunks
from evaluation import evaluate_dataset, get_quality_badge


# Page configuration
st.set_page_config(
    page_title="LLM Dataset Builder",
    page_icon="📄",
    layout="wide"
)

# Title and description
st.title("📄 LLM Dataset Builder")
st.markdown("Upload and process text files for your AI dataset")

# Info box for file permission guidance
with st.expander("❓ Having trouble uploading files? (Click to expand)", expanded=False):
    st.markdown("""
    ### 🔧 Troubleshooting File Upload Issues
    
    **If you see "403 Forbidden" or "Permission Denied" errors:**
    
    1. **For OneDrive files:** Copy the file to your **Documents** or **Desktop** folder (not inside OneDrive)
    2. **If file is open:** Close the file if it's open in another application (PDF reader, Excel, etc.)
    3. **File permissions:** Right-click file → Properties → Security → Ensure your user has "Read" permission
    
    **Best practices:**
    - Use local folders instead of OneDrive for uploads
    - Ensure PDFs are not password-protected
    - Scanned PDFs (image-only) won't work without OCR
    """)

# Sidebar for file upload
st.sidebar.header("File Upload")
uploaded_file = st.sidebar.file_uploader(
    "Choose a file",
    type=["txt", "pdf"],
    help="Supported formats: .txt and .pdf"
)

# Main content area
st.header("Document Content")

if uploaded_file is not None:
    # Display file information
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("File Name", uploaded_file.name)
    with col2:
        st.metric("File Type", uploaded_file.type)
    with col3:
        file_size_kb = uploaded_file.size / 1024
        st.metric("File Size", f"{file_size_kb:.2f} KB")
    
    # Check file size limit
    max_size_mb = 5
    if uploaded_file.size > max_size_mb * 1024 * 1024:
        st.error(f"❌ File too large! Maximum size is {max_size_mb}MB")
    else:
        st.divider()
        
        # Process the file
        result = process_uploaded_file(uploaded_file)
        
        if result['success']:
            st.success("✅ File processed successfully!")
            
            content = result['content']
            char_count = len(content)
            
            st.divider()
            
            # Show original content preview
            st.subheader("📋 Original Content Preview")
            preview_length = 500
            if char_count > preview_length:
                preview_text = content[:preview_length] + "...\n\n(Preview limited to 500 characters)"
                st.info(f"📊 Total content: {char_count} characters")
            else:
                preview_text = content
            
            st.text_area(
                "Content Preview",
                value=preview_text,
                height=200,
                disabled=True
            )
            
            st.divider()
            
            # Chunking controls
            st.subheader("⚙️ Chunking Settings")
            
            # Chunking strategy
            col_mode, col_boundary = st.columns(2)
            with col_mode:
                mode = st.radio(
                    "Chunking Strategy",
                    options=["words", "characters"],
                    horizontal=True,
                    help="Words: Split by word count (recommended). Characters: Split by character count (better for formatting)."
                )
            with col_boundary:
                smart_boundaries = st.checkbox(
                    "Smart Sentence Boundaries",
                    value=True,
                    help="Try to end chunks at sentence boundaries (.) for better context."
                )
            
            # Chunking parameters
            col1, col2 = st.columns(2)
            with col1:
                chunk_size = st.slider(
                    f"Chunk Size ({mode})",
                    min_value=100,
                    max_value=1000,
                    value=500,
                    step=50,
                    help=f"Number of {mode} units per chunk. Larger = fewer chunks, better context."
                )
            with col2:
                overlap = st.slider(
                    f"Overlap ({mode})",
                    min_value=0,
                    max_value=200,
                    value=50,
                    step=10,
                    help=f"Overlapping {mode} between chunks. Maintains context continuity."
                )
            
            qa_pairs_per_chunk = st.slider(
                "Q&A pairs per chunk",
                min_value=1,
                max_value=5,
                value=2,
                step=1,
                help="Number of Q&A pairs to generate for each processed chunk."
            )
            
            # Validate inputs and create chunks
            try:
                if overlap >= chunk_size:
                    st.error(f"❌ Overlap ({overlap}) must be less than chunk size ({chunk_size})!")
                else:
                    chunks = chunk_text(
                        content,
                        chunk_size=chunk_size,
                        overlap=overlap,
                        mode=mode,
                        smart_boundaries=smart_boundaries,
                    )
                    stats = get_chunk_stats(chunks)
                    
                    if stats['total_chunks'] > 1:
                        max_chunks_to_process = st.slider(
                            "Chunks to process",
                            min_value=1,
                            max_value=min(5, stats['total_chunks']),
                            value=min(3, stats['total_chunks']),
                            step=1,
                            help="Limit the number of chunks sent to the LLM for demo speed and cost control."
                        )
                    else:
                        max_chunks_to_process = 1
                        st.info("Only one chunk is available, so the app will process that single chunk.")
                    
                    st.divider()
                    
                    # Display chunk statistics
                    st.subheader("📊 Chunk Statistics")
                    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                    
                    with stat_col1:
                        st.metric("Total Chunks", stats['total_chunks'])
                    with stat_col2:
                        st.metric("Total Words", stats['total_words'])
                    with stat_col3:
                        st.metric("Avg Words/Chunk", stats['avg_words_per_chunk'])
                    with stat_col4:
                        st.metric("Avg Chars/Chunk", stats['avg_chars_per_chunk'])
                    
                    stat_col5, stat_col6 = st.columns(2)
                    with stat_col5:
                        st.metric("Min Words (Chunk)", stats['min_words'])
                    with stat_col6:
                        st.metric("Max Words (Chunk)", stats['max_words'])
                    
                    st.divider()
                    
                    # Preview chunks using helper function
                    st.subheader("👀 Chunk Preview")
                    preview_num = min(2, len(chunks))
                    st.info(f"Showing first {preview_num} of {len(chunks)} chunks")
                    
                    preview_list = preview_chunks(chunks, n=2)
                    for idx, chunk in enumerate(preview_list):
                        chunk_word_count = len(chunk.split())
                        chunk_char_count = len(chunk)
                        with st.expander(f"📌 Chunk {idx + 1} ({chunk_word_count} words, {chunk_char_count} chars)"):
                            st.text(chunk)
                    
                    st.divider()
                    
                    # Q&A generation section
                    st.subheader("🧠 Generate Q&A")
                    st.info("Only the first selected chunks are processed to keep the demo fast and cost-effective.")
                    
                    # Generate Dataset Section - UNIFIED PIPELINE
                    st.subheader("🚀 Generate Full Dataset")
                    st.markdown("**Pipeline:** Clean → Chunk → Generate Q&A → Evaluate → Export")
                    
                    # Check OpenAI API Key
                    api_key = os.getenv("OPENAI_API_KEY")
                    if not api_key:
                        st.warning(
                            "⚠️ **OpenAI API Key Not Found**\n\n"
                            "To generate Q&A pairs, you need to set your OpenAI API key.\n\n"
                            "**How to set it:**\n"
                            "1. Get your API key from https://platform.openai.com/api-keys\n"
                            "2. Set the environment variable:\n\n"
                            "   **Windows (PowerShell):**\n"
                            "   ```\n"
                            "   $env:OPENAI_API_KEY='your-api-key-here'\n"
                            "   ```\n\n"
                            "   **Windows (CMD):**\n"
                            "   ```\n"
                            "   set OPENAI_API_KEY=your-api-key-here\n"
                            "   ```\n\n"
                            "   **Mac/Linux:**\n"
                            "   ```\n"
                            "   export OPENAI_API_KEY='your-api-key-here'\n"
                            "   ```\n\n"
                            "3. Restart the Streamlit app"
                        )
                    
                    # Quality threshold slider
                    quality_threshold = st.slider(
                        "Quality Threshold",
                        min_value=0.0,
                        max_value=1.0,
                        value=0.5,
                        step=0.1,
                        help="Minimum quality score to keep Q&A pairs (0.0 = keep all, 1.0 = keep only perfect)"
                    )
                    
                    # Main Generate Dataset button
                    generate_col1, generate_col2, generate_col3 = st.columns(3)
                    with generate_col1:
                        generate_dataset = st.button(
                            "🎯 Generate Dataset", 
                            type="primary" if api_key else "secondary",
                            disabled=not api_key,
                            use_container_width=True
                        )
                    
                    if generate_dataset:
                        with st.spinner("⏳ Starting full pipeline..."):
                            # Step 1: Chunk the text
                            st.info("📍 Step 1/4: Creating chunks...")
                            
                            # Step 2: Generate Q&A
                            st.info("📍 Step 2/4: Generating Q&A pairs...")
                            qa_chunks = chunks[:max_chunks_to_process]
                            qa_pairs = []
                            progress_bar = st.progress(0)
                            chunk_errors = []
                            
                            for idx, chunk in enumerate(qa_chunks):
                                try:
                                    results = generate_qa_pairs(chunk, max_pairs=qa_pairs_per_chunk)
                                    if results:
                                        qa_pairs.extend(results)
                                    progress_bar.progress((idx + 1) / len(qa_chunks))
                                except Exception as e:
                                    error_message = f"Chunk {idx + 1}: {str(e)}"
                                    chunk_errors.append(error_message)
                                    st.warning(f"⚠️ {error_message}")
                            
                            if not qa_pairs:
                                st.error("❌ Failed to generate any Q&A pairs. Please check your OpenAI API configuration.")
                                if chunk_errors:
                                    st.error("Last error: " + chunk_errors[-1])
                                    if len(chunk_errors) > 1:
                                        st.info("See earlier warnings for additional chunk errors.")
                                    if 'quota' in chunk_errors[-1].lower() or 'insufficient_quota' in chunk_errors[-1].lower() or '429' in chunk_errors[-1]:
                                        st.info(
                                            "💡 It looks like your OpenAI quota is exhausted. "
                                            "Please check your OpenAI billing plan or replace your API key with one that has available credits."
                                        )
                            else:
                                st.success(f"✅ Generated {len(qa_pairs)} Q&A pairs from {len(qa_chunks)} chunks")
                                
                                # Step 3: Evaluate Dataset
                                st.info("📍 Step 3/4: Evaluating quality...")
                                with st.spinner("Evaluating Q&A quality..."):
                                    eval_result = evaluate_dataset(qa_pairs, threshold=quality_threshold)
                                
                                filtered_qas = eval_result['filtered_qa_list']
                                stats = eval_result['statistics']
                                top_qas = eval_result['top_qas']
                                
                                st.success("✅ Evaluation complete!")
                                
                                # Step 4: Display Results
                                st.info("📍 Step 4/4: Displaying results...")
                                
                                # Summary Statistics
                                st.subheader("📊 Summary Statistics")
                                stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)
                                with stat_col1:
                                    st.metric("Total Generated", stats['total_evaluated'])
                                with stat_col2:
                                    st.metric("High Quality", stats['high_quality_count'])
                                with stat_col3:
                                    st.metric("Retention Rate", f"{stats['quality_retention_rate']:.1%}")
                                with stat_col4:
                                    st.metric("Avg Score", f"{stats['average_score']:.2f}")
                                
                                # Quality Distribution
                                st.subheader("📈 Quality Distribution")
                                dist_col1, dist_col2, dist_col3 = st.columns(3)
                                with dist_col1:
                                    st.metric("🟢 High (≥0.75)", stats['quality_distribution']['high'])
                                with dist_col2:
                                    st.metric("🟡 Medium (0.5-0.75)", stats['quality_distribution']['medium'])
                                with dist_col3:
                                    st.metric("🔴 Low (<0.5)", stats['quality_distribution']['low'])
                                
                                # Top Quality Q&As (Highlighted)
                                if top_qas:
                                    st.subheader("🏆 Top Quality Q&As")
                                    for idx, qa in enumerate(top_qas[:3], start=1):
                                        badge_color = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(qa['quality_badge'], "⚪")
                                        with st.expander(f"{badge_color} #{idx} - Score: {qa['final_score']:.2f}"):
                                            col_q, col_s = st.columns([0.85, 0.15])
                                            with col_q:
                                                st.markdown(f"**Q:** {qa['question']}")
                                                st.markdown(f"**A:** {qa['answer']}")
                                            with col_s:
                                                st.markdown(f"**Score:** {qa['final_score']:.2f}")
                                                st.markdown(f"**Rel:** {qa['relevance']:.2f}")
                                                st.markdown(f"**Clar:** {qa['clarity']:.2f}")
                                                st.markdown(f"**Comp:** {qa['completeness']:.2f}")
                                
                                # Results Table (Dataframe)
                                st.subheader("📋 All Results")
                                
                                if filtered_qas:
                                    # Prepare dataframe
                                    df_results = []
                                    for qa in filtered_qas:
                                        df_results.append({
                                            "Question": qa.get('question', ''),
                                            "Answer": qa.get('answer', ''),
                                            "Score": f"{qa.get('final_score', 0):.2f}",
                                            "Quality": qa.get('quality_badge', 'Unknown'),
                                            "Relevance": f"{qa.get('relevance', 0):.2f}",
                                            "Clarity": f"{qa.get('clarity', 0):.2f}",
                                            "Completeness": f"{qa.get('completeness', 0):.2f}"
                                        })
                                    
                                    df = pd.DataFrame(df_results)
                                    st.dataframe(df, use_container_width=True, hide_index=True)
                                    
                                    # Export Options
                                    st.subheader("⬇️ Export Options")
                                    exp_col1, exp_col2, exp_col3 = st.columns(3)
                                    
                                    with exp_col1:
                                        csv_data = df.to_csv(index=False)
                                        st.download_button(
                                            label="📊 Download CSV",
                                            data=csv_data,
                                            file_name=f"{uploaded_file.name.split('.')[0]}_qa_pairs.csv",
                                            mime="text/csv"
                                        )
                                    
                                    with exp_col2:
                                        st.download_button(
                                            label="📑 Download JSON",
                                            data=json.dumps(filtered_qas, indent=2),
                                            file_name=f"{uploaded_file.name.split('.')[0]}_qa_pairs.json",
                                            mime="application/json"
                                        )
                                    
                                    with exp_col3:
                                        st.info("✅ Dataset ready for fine-tuning!")
                                
                                else:
                                    st.warning(f"⚠️ No Q&A pairs passed quality threshold ({quality_threshold}). Try lowering the threshold.")
                                
                                # Rejected Q&As Analysis
                                rejected_qas = [qa for qa in eval_result['filtered_qa_list'] + [qa for qa in qa_pairs if qa not in [f for f in filtered_qas]] if qa.get('final_score', 0) < quality_threshold]
                                if rejected_qas:
                                    with st.expander(f"❌ Rejected Q&As ({len(rejected_qas)}) - Analysis"):
                                        st.write(f"**Total rejected:** {len(rejected_qas)} out of {len(qa_pairs)}")
                                        for idx, qa in enumerate(rejected_qas[:10], start=1):
                                            st.markdown(f"**{idx}.** {qa.get('question', '')}")
                                            st.caption(f"Score: {qa.get('final_score', 0):.2f} | Reason: {qa.get('reject_reason', 'N/A')}")
                                        if len(rejected_qas) > 10:
                                            st.info(f"... and {len(rejected_qas) - 10} more rejected Q&As")
                                
                                # Detailed Metrics
                                with st.expander("📈 Detailed Quality Metrics"):
                                    metric_col1, metric_col2, metric_col3 = st.columns(3)
                                    with metric_col1:
                                        st.write(f"**Average Relevance:** {stats['average_relevance']:.3f}")
                                    with metric_col2:
                                        st.write(f"**Average Clarity:** {stats['average_clarity']:.3f}")
                                    with metric_col3:
                                        st.write(f"**Average Completeness:** {stats['average_completeness']:.3f}")
                    
                    st.divider()
                    
                    # All chunks in expandable section
                    with st.expander("📚 View All Chunks"):
                        for idx, chunk in enumerate(chunks):
                            chunk_word_count = len(chunk.split())
                            st.write(f"**Chunk {idx + 1}** ({chunk_word_count} words)")
                            st.text(chunk)
                            st.divider()
                    
                    st.divider()
                    
                    # Download options for raw files
                    st.subheader("⬇️ Download Raw Files")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.download_button(
                            label="📝 Download Original Text",
                            data=content,
                            file_name=f"{uploaded_file.name.split('.')[0]}_extracted.txt",
                            mime="text/plain"
                        )
                    
                    with col2:
                        chunks_json = json.dumps({
                            'filename': uploaded_file.name,
                            'total_chunks': stats['total_chunks'],
                            'chunk_size': chunk_size,
                            'overlap': overlap,
                            'mode': mode,
                            'smart_boundaries': smart_boundaries,
                            'statistics': stats,
                            'chunks': chunks
                        }, indent=2)
                        
                        st.download_button(
                            label="🎯 Download Chunks (JSON)",
                            data=chunks_json,
                            file_name=f"{uploaded_file.name.split('.')[0]}_chunks.json",
                            mime="application/json"
                        )
            except ValueError as e:
                st.error(f"❌ Chunking Error: {str(e)}")
        else:
            error_msg = result['error']
            st.error(f"❌ File Processing Error: {error_msg}")
            
            # Provide diagnostic hints for common issues
            if "encrypted" in error_msg.lower() or "password" in error_msg.lower():
                st.info("💡 **Hint:** The PDF appears to be password-protected. Try opening it with your PDF reader first and saving it without protection.")
            elif "corrupted" in error_msg.lower() or "unsupported" in error_msg.lower():
                st.info("💡 **Hint:** The PDF file may be corrupted or in an unsupported format. Try re-saving it or converting it to a standard PDF format.")
            elif "permission" in error_msg.lower() or "403" in error_msg.lower() or "forbidden" in error_msg.lower():
                st.info("💡 **Hint:** There may be a permission issue with the file. If the file is in OneDrive, try:")
                st.write("• Copy it to a local folder (not OneDrive)")
                st.write("• Ensure the file is not currently open in another application")
                st.write("• Check file permissions in Windows Explorer")
            elif "extract" in error_msg.lower() or "scanned" in error_msg.lower():
                st.info("💡 **Hint:** The PDF contains scanned images without readable text. OCR support is not currently available. Try using an OCR tool first to convert the images to text.")

else:
    st.info("👈 Upload a file from the sidebar to get started")
