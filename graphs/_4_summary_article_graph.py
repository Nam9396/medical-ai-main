from setting import summary_article_keypoints_prompt_template, get_rag_model
from langchain_core.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain 
from concurrent.futures import ThreadPoolExecutor

## các đề mục cần quan tâm khi phân tích một bài báo khoa học
## Thông tin chung: tiêu đề, tác giả chính, quốc gia (general_info)
## Bối cảnh nghiên cứu: bối cảnh nghiên cứu chính (research_background)
## Mục tiêu và câu hỏi nghiên cứu (research_purpose)
## Thiết kế nghiên cứu (research_design)
## Đối tượng nghiên cứu, tiêu chí chọn mẫu (eligibility_criteria) 
## Phương pháp: Quy trình tiến hành, công cụ đo lường (research_method)
## Cỡ mẫu: số người tham gia, cách tính cỡ mẫu (sample_size)
## Kết quả: kết quả chính và phụ (research_result)
## Kết luận: kết luận chung nhất (research_conclusion)
## Hạn chế của nghiên cứu (research_limit)

summary_article_keypoints_prompt = PromptTemplate(
    template=summary_article_keypoints_prompt_template, 
    input_variables=["topic", "context"]
)

model = get_rag_model()

general_info_kw = [
    "title of the study",
    "author",
    "country of study",
    "conducted in",
    "location of study",
    "study site",
    "setting",
    "geographic location"
]

research_background_kw = [
    "background",
    "rationale",
    "context of the study",
    "knowledge gap",
    "why this study",
    "the need for this study",
    "scientific background",
]

research_purpose_kw = [
    "objective of the study",
    "research purpose",
    "goal of the study"
]

research_design_kw = [
    "study design",
    "design of the study",
    "research design",
    "type of study"
]

eligibility_criteria_kw = [
    "inclusion criteria",
    "exclusion criteria",
    "eligibility criteria",
    "study population",
    "entry criteria",
    "who were eligible"
]

research_method_kw = [
    "methods",
    "study procedures",
    "research method",
    "methodology",
    "data collection",
]

sample_size_kw = [
    "sample size",
    "number of participants",
    "number of subjects",
    "study population size",
    "total participants"
]

research_result_kw = [
    "results",
    "findings",
    "outcomes",
    "primary results",
    "secondary results",
    "key findings",
]

research_conclusion_kw = [
    "conclusions",
    "study conclusion",
    "in summary",
    "our findings suggest"
]

research_limit_kw = [
    "limitations",
    "study limitations",
    "research limitations",
    "methodological limitations"
]



def relevant_doc_search(expanded_keywords, vectorstore, top_k=10):
    all_relevant_docs = []
    for kw in expanded_keywords:
        docs = vectorstore.similarity_search(kw, k=top_k)
        all_relevant_docs.extend(docs)
    # bỏ trùng lặp theo chunk_id
    seen = set()
    filtered_relevant_docs = []
    for d in all_relevant_docs:
        meta_tuple = tuple(sorted(d.metadata.items()))
        if meta_tuple not in seen:
            filtered_relevant_docs.append(d)
            seen.add(meta_tuple)
    return filtered_relevant_docs

def evaluate_doc(topic, expanded_keywords, vectorstore):
    filtered_relevant_docs = relevant_doc_search(expanded_keywords, vectorstore)
    doc_chain = create_stuff_documents_chain(model, summary_article_keypoints_prompt)
    response = doc_chain.invoke({
        "input": topic, 
        "context": filtered_relevant_docs
    })
    return response



keyword_list = [general_info_kw, research_background_kw, research_purpose_kw, research_design_kw, eligibility_criteria_kw, research_method_kw, sample_size_kw, research_result_kw, research_conclusion_kw, research_limit_kw]


topic_list = [
    "What is the general metadata of the study, including the title, the main author, the country where the research was conducted, and the year the study was conducted?",
    "What is the main research context or background that motivated this study?",
    "What are the specific objectives and research questions the study aims to answer?",
    "What type of research design was used, and why was it chosen for this study?",
    "Who were the study participants, and what inclusion or exclusion criteria were applied in selecting them?",
    "What procedures and measurement tools were used to conduct the study?",
    "How many participants were included in the study, and how was the sample size determined?",
    "What were the primary and secondary findings of the study?",
    "What overall conclusions did the authors draw from the findings?",
    "What limitations did the study acknowledge, and how might they affect the interpretation of the results?"
]

topic_kw_list = list(zip(topic_list, keyword_list))

def orchestrate_all_in_parallel(vectorstore):
    results = {}

    with ThreadPoolExecutor(max_workers=len(keyword_list)) as executor:
        futures = {
            executor.submit(evaluate_doc, topic, kw, vectorstore): topic
            for topic, kw in topic_kw_list
        }
        for future in futures:
            topic = futures[future]
            output = future.result()
            results[topic] = output

    return results