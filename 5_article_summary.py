import streamlit as st
import time 

from core.parsing import read_file
from core.chunking import chunk_files
from core.embedding import create_index_with_cache
from graphs._4_summary_article_graph import orchestrate_all_in_parallel     
from components.ui import display_general_error, display_general_warning, display_retry_loop_error

st.title("Tóm tắt nghiên cứu")

if "input_files" not in st.session_state:
    st.session_state["input_files"] = None

def handle_uploaded_files_change():
    if not st.session_state["input_files"]:
        st.session_state["input_files"] = None
    else: 
        del st.session_state["input_files"]

uploaded_file = st.file_uploader(
    label="Tải lên một file pdf", 
    help="Chỉ xử lý file chứa nội dung có thể bôi đen và copy paste. Không chấp nhận file pdf chứa nội dung là hình ảnh scan.",
    type=["pdf"], 
    accept_multiple_files=False,
    on_change=handle_uploaded_files_change
)

def process_docs():
    try: 
        st.session_state["input_files"] = read_file(file=uploaded_file, removed_words="")
        st.toast("Hoàn thành đọc và làm sạch văn bản.")
    except Exception as e:
        display_general_error(e=e, message="Phát sinh lỗi trong quá trình đọc file. Xin đảm bảo file không bị gián đoạn, không mã hóa.")

col1, col2, col3 = st.columns(3)

with col2:
    st.button(
        "Xử lý văn bản",
        use_container_width=True, 
        on_click=process_docs,
        disabled=True if not uploaded_file else False
    )

if not uploaded_file or not st.session_state["input_files"]:
    st.stop()

chunks_store = chunk_files(st.session_state["input_files"], chunk_size=300, chunk_overlap=50)

if len(chunks_store["docs"]) == 0:
    display_general_warning(message="File không có nội dung hoặc nội dung là hình ảnh scan. Bấm đặt lại, xóa file cũ và tải lên file có nội dung.")



with st.spinner("Đang xử lý văn bản và trả lời ... Vui lòng đợi trong giây lát⏳", show_time=True):     
    try: 
        vector_store = create_index_with_cache(store_id=chunks_store["store_id"], _docs=chunks_store["docs"])
    except Exception as e: 
        display_general_error(e=e, message="Phát sinh lỗi trong quá trình lập chỉ mục nội dung. Nguyên nhân: file bị lỗi hoặc liên quan đến mạng.")
        
    response = None
    
    for attempt in range(3):
        try:
            response = orchestrate_all_in_parallel(vectorstore=vector_store)
            break
        except Exception as e:
            display_retry_loop_error(e)
            time.sleep(2)
    
    if response is None:
        st.error(f"[FAILED] Thất bại sau 3 lần thử. Tải lại chương trình.")
        st.stop()

    
    for topic, content in response.items():
        st.markdown(f"##### {topic}")
        st.write(content)
        st.markdown("---")

    


        















    
    

