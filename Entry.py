import streamlit as st
from components.sidebar import sidebar

st.set_page_config(layout="centered")

introduction_page = st.Page("1_introduction.py", title="Giới thiệu", icon=":material/emoji_people:")
qa_rag_page = st.Page("2_qa_rag.py", title="Q&A", icon=":material/forum:")
filter_documents_page = st.Page("3_filter_documents.py", title="Bộ lọc nội dung", icon=":material/feature_search:")
rewrite_overall_page = st.Page("4_rewrite_overall.py", title="Viết lại văn bản", icon=":material/edit_square:")
article_summary_page = st.Page("5_article_summary.py", title="Tóm tắt nghiên cứu", icon=":material/summarize:")

# rewrite_overall_page = st.Page("3_rewrite_overall.py", title="Viết lại văn bản", icon=":material/edit_square:")
# rewrite_topic_page = st.Page("4_synthesize_topic.py", title="Tổng hợp theo chủ đề", icon=":material/tag:")
# pubmed_search_page = st.Page("5_search_pubmed.py", title="Pubmed Search", icon=":material/search:")
# pmc_search_answer_page = st.Page("6_search_answer_pmc.py", title="PMC Search and Answer", icon=":material/book_4:")


pg = st.navigation([
    introduction_page, 
    qa_rag_page, 
    filter_documents_page, 
    rewrite_overall_page, 
    article_summary_page
])

sidebar()

pg.run()


